#include "operator/join_operator_methods/partitioned_join_window.h"
#include "operator/join_operator_methods/shared_join_window.h"
#include "operator/join_operator_methods/vsjoin_components/layered_window.h"
#include "utils/metrics/native_join_breakdown.h"

#include <sys/resource.h>
#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace sageFlow;

struct PairHash {
    size_t operator()(const std::pair<uint64_t, uint64_t>& p) const noexcept {
        return std::hash<uint64_t>{}(p.first * 0x9e3779b97f4a7c15ULL ^ p.second);
    }
};

struct RunResult {
    std::string tag;
    std::string method;
    int p;
    double exec_ms;
    double tput;
    double p99_ms;
    size_t raw_pairs;
    size_t unique_pairs;
    double recall;
    double precision;
    double user_s;
    double sys_s;
    long nvcsw;
};

static std::vector<std::vector<float>> loadBin(const std::string& path, uint32_t& n, uint32_t& dim) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    in.read(reinterpret_cast<char*>(&n), 4);
    in.read(reinterpret_cast<char*>(&dim), 4);
    std::vector<std::vector<float>> vecs(n, std::vector<float>(dim));
    for (auto& v : vecs) {
        in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(dim * sizeof(float)));
    }
    return vecs;
}

template <typename EngineFn, typename WmFn>
static RunResult runBench(const std::string& tag, const std::string& method,
                          const std::vector<std::vector<float>>& vecs,
                          int p, int64_t window_ms,
                          const std::unordered_set<std::pair<uint64_t, uint64_t>, PairHash>* oracle,
                          std::unordered_set<std::pair<uint64_t, uint64_t>, PairHash>* out_pairs,
                          EngineFn&& run_op, WmFn&& advance_wm) {
    const size_t n = vecs.size();
    const int dim = static_cast<int>(vecs[0].size());
    std::vector<std::shared_ptr<const VectorRecord>> left_recs(n), right_recs(n);
    for (size_t i = 0; i < n; ++i) {
        const int64_t ts = static_cast<int64_t>(i) * 10;
        left_recs[i] = std::make_shared<VectorRecord>(i + 1, ts, dim, DataType::Float32,
                                                      const_cast<char*>(reinterpret_cast<const char*>(vecs[i].data())));
        right_recs[i] = std::make_shared<VectorRecord>(1000000000ULL + i, ts, dim, DataType::Float32,
                                                       const_cast<char*>(reinterpret_cast<const char*>(vecs[i].data())));
    }

    std::vector<std::vector<std::pair<uint64_t, uint64_t>>> local_pairs(static_cast<size_t>(p));
    std::vector<std::vector<double>> local_lat_ms(static_cast<size_t>(p));
    std::vector<std::atomic<int64_t>> prog(static_cast<size_t>(p));
    for (auto& a : prog) a.store(0, std::memory_order_relaxed);
    std::atomic<int64_t> last_wm{0};
    std::barrier start(p);

    struct rusage ru0{}, ru1{};
    getrusage(RUSAGE_SELF, &ru0);
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<std::jthread> workers;
    workers.reserve(static_cast<size_t>(p));
    for (int w = 0; w < p; ++w) {
        workers.emplace_back([&, w] {
            auto& lp = local_pairs[static_cast<size_t>(w)];
            auto& ll = local_lat_ms[static_cast<size_t>(w)];
            lp.reserve(8192);
            ll.reserve(n * 2 / static_cast<size_t>(p) + 64);
            start.arrive_and_wait();
            for (size_t i = static_cast<size_t>(w); i < n; i += static_cast<size_t>(p)) {
                const auto s0 = std::chrono::steady_clock::now();
                auto ml = run_op(left_recs[i], 0, static_cast<size_t>(w));
                const auto s1 = std::chrono::steady_clock::now();
                ll.push_back(std::chrono::duration<double, std::milli>(s1 - s0).count());
                for (const auto& m : ml) lp.emplace_back(left_recs[i]->uid_, m->uid_);

                const auto s2 = std::chrono::steady_clock::now();
                auto mr = run_op(right_recs[i], 1, static_cast<size_t>(w));
                const auto s3 = std::chrono::steady_clock::now();
                ll.push_back(std::chrono::duration<double, std::milli>(s3 - s2).count());
                for (const auto& m : mr) lp.emplace_back(m->uid_, right_recs[i]->uid_);

                const int64_t cur_t = static_cast<int64_t>(i) * 10;
                prog[static_cast<size_t>(w)].store(cur_t, std::memory_order_release);
                if (w == 0 && ((i / static_cast<size_t>(p)) & 63) == 63) {
                    int64_t mn = cur_t;
                    for (int j = 0; j < p; ++j) {
                        mn = std::min(mn, prog[static_cast<size_t>(j)].load(std::memory_order_acquire));
                    }
                    int64_t prev = last_wm.load(std::memory_order_relaxed);
                    if (mn > prev && last_wm.compare_exchange_strong(prev, mn)) {
                        advance_wm(mn, mn);
                    }
                }
            }
            prog[static_cast<size_t>(w)].store(std::numeric_limits<int64_t>::max(), std::memory_order_release);
        });
    }
    workers.clear();

    const auto t1 = std::chrono::steady_clock::now();
    getrusage(RUSAGE_SELF, &ru1);

    const double exec_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double tput = static_cast<double>(n * 2) / (exec_ms / 1000.0);

    std::vector<double> all_lat;
    size_t raw_pairs = 0;
    for (int w = 0; w < p; ++w) {
        raw_pairs += local_pairs[static_cast<size_t>(w)].size();
        all_lat.insert(all_lat.end(), local_lat_ms[static_cast<size_t>(w)].begin(),
                       local_lat_ms[static_cast<size_t>(w)].end());
    }
    std::sort(all_lat.begin(), all_lat.end());
    const double p99_ms = all_lat.empty() ? 0.0 : all_lat[static_cast<size_t>(0.99 * (all_lat.size() - 1))];

    std::unordered_set<std::pair<uint64_t, uint64_t>, PairHash> uniq;
    uniq.reserve(raw_pairs + 16);
    for (const auto& v : local_pairs) {
        for (const auto& pr : v) uniq.insert(pr);
    }

    double recall = 100.0, prec = 100.0;
    if (oracle) {
        size_t tp = 0;
        for (const auto& pr : uniq) {
            if (oracle->count(pr)) ++tp;
        }
        recall = oracle->empty() ? 100.0 : (100.0 * static_cast<double>(tp) / static_cast<double>(oracle->size()));
        prec = uniq.empty() ? 100.0 : (100.0 * static_cast<double>(tp) / static_cast<double>(uniq.size()));
    }
    if (out_pairs) {
        *out_pairs = std::move(uniq);
    }

    const double user_s = (ru1.ru_utime.tv_sec - ru0.ru_utime.tv_sec) + (ru1.ru_utime.tv_usec - ru0.ru_utime.tv_usec) * 1e-6;
    const double sys_s = (ru1.ru_stime.tv_sec - ru0.ru_stime.tv_sec) + (ru1.ru_stime.tv_usec - ru0.ru_stime.tv_usec) * 1e-6;
    const long nvcsw = ru1.ru_nvcsw - ru0.ru_nvcsw;

    RunResult r{tag, method, p, exec_ms, tput, p99_ms, raw_pairs,
                out_pairs ? out_pairs->size() : uniq.size(), recall, prec, user_s, sys_s, nvcsw};
    std::cout << std::left << std::setw(30) << r.tag
              << " | " << std::right << std::setw(7) << std::fixed << std::setprecision(1) << r.exec_ms << "ms"
              << " | " << std::setw(8) << std::setprecision(0) << r.tput << "/s"
              << " | p99=" << std::setw(6) << std::setprecision(2) << r.p99_ms << "ms"
              << " | R=" << std::setw(6) << std::setprecision(2) << r.recall << "%"
              << " P=" << std::setw(6) << r.precision << "%"
              << " dup=" << (r.raw_pairs - r.unique_pairs)
              << " | nvcsw=" << r.nvcsw << " sys=" << std::setprecision(2) << r.sys_s << "s\n";
    return r;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: x86_4family_bench <sift12k.bin> <out.json>\n";
        return 1;
    }
    uint32_t n = 0, dim = 0;
    auto vecs = loadBin(argv[1], n, dim);
    const int64_t window_ms = 60000;  // W=6K/side = 12K active
    const double th = 0.96;

    std::unordered_set<std::pair<uint64_t, uint64_t>, PairHash> oracle;
    std::vector<RunResult> results;

    auto runSuite = [&](int p, bool build_oracle) {
        std::cout << "\n=== x86_64 Intel i7-12700KF (AVX2/FMA) P=" << p << " SIFT-12K W=6K th=0.96 ===\n";
        auto makeBase = [&]() {
            JoinStrategyConfig c;
            c.dimension = static_cast<int>(dim);
            c.similarity_threshold = th;
            c.similarity_alpha = 0.1;
            c.window_size_ms = window_ms;
            c.num_partitions = std::max(8, p);
            c.ivf_nlist = 32;
            c.ivf_nprobes = 8;
            c.hnsw_m = 16;
            c.hnsw_ef_construction = 32;
            c.hnsw_ef_search = 32;
            c.clustered_training_samples = 32;
            c.s3j_num_centroids = std::max(16, p);
            c.s3j_enable_adaptive = true;
            c.vsjoin_rebuild_interval_ms = 5;
            c.vsjoin_rebuild_threshold = 128;
            c.vsjoin_compact_threshold = 1024;
            c.vsjoin_local_shards = 1;
            return c;
        };

        // 1. shared_bf
        {
            auto c = makeBase(); c.algorithm = JoinAlgorithm::BRUTEFORCE;
            SharedJoinWindow win(c, window_ms);
            results.push_back(runBench("x86_P" + std::to_string(p) + "_shared_bf", "shared_bf", vecs, p, window_ms,
                build_oracle ? nullptr : &oracle, build_oracle ? &oracle : nullptr,
                [&](const auto& r, size_t s, size_t) { return win.insertAndProbe(r, s); },
                [&](int64_t l, int64_t r) { win.advanceWatermarks(l, r); }));
        }
        // 2. shared_ivf
        {
            auto c = makeBase(); c.algorithm = JoinAlgorithm::IVF;
            SharedJoinWindow win(c, window_ms);
            results.push_back(runBench("x86_P" + std::to_string(p) + "_shared_ivf", "shared_ivf", vecs, p, window_ms,
                &oracle, nullptr,
                [&](const auto& r, size_t s, size_t) { return win.insertAndProbe(r, s); },
                [&](int64_t l, int64_t r) { win.advanceWatermarks(l, r); }));
        }
        // 3. shared_hnsw
        {
            auto c = makeBase(); c.algorithm = JoinAlgorithm::HNSW;
            SharedJoinWindow win(c, window_ms);
            results.push_back(runBench("x86_P" + std::to_string(p) + "_shared_hnsw", "shared_hnsw", vecs, p, window_ms,
                &oracle, nullptr,
                [&](const auto& r, size_t s, size_t) { return win.insertAndProbe(r, s); },
                [&](int64_t l, int64_t r) { win.advanceWatermarks(l, r); }));
        }
        // 4. cluster_exact (lock-free)
        {
            auto c = makeBase(); c.algorithm = JoinAlgorithm::CLUSTERED_JOIN; c.clustered_multicast_k = 0;
            PartitionedJoinWindow win(c, window_ms);
            results.push_back(runBench("x86_P" + std::to_string(p) + "_cluster_exact", "cluster_exact", vecs, p, window_ms,
                &oracle, nullptr,
                [&](const auto& r, size_t s, size_t) { return win.insertAndProbe(r, s); },
                [&](int64_t l, int64_t r) { win.advanceWatermarks(l, r); }));
        }
        // 5. cluster_k2 (lock-free)
        {
            auto c = makeBase(); c.algorithm = JoinAlgorithm::CLUSTERED_JOIN; c.clustered_multicast_k = 2;
            PartitionedJoinWindow win(c, window_ms);
            results.push_back(runBench("x86_P" + std::to_string(p) + "_cluster_k2", "cluster_k2", vecs, p, window_ms,
                &oracle, nullptr,
                [&](const auto& r, size_t s, size_t) { return win.insertAndProbe(r, s); },
                [&](int64_t l, int64_t r) { win.advanceWatermarks(l, r); }));
        }
        // 6. s3j (official 2-layer lock-free)
        {
            auto c = makeBase(); c.algorithm = JoinAlgorithm::S3J;
            PartitionedJoinWindow win(c, window_ms);
            results.push_back(runBench("x86_P" + std::to_string(p) + "_s3j", "s3j", vecs, p, window_ms,
                &oracle, nullptr,
                [&](const auto& r, size_t s, size_t) { return win.insertAndProbe(r, s); },
                [&](int64_t l, int64_t r) { win.advanceWatermarks(l, r); }));
        }
        // 7. vs_bf_pdx
        {
            auto c = makeBase(); c.algorithm = JoinAlgorithm::VSJOIN;
            c.vsjoin_global_index_type = VSJoinIndexType::BRUTEFORCE;
            c.vsjoin_local_index_type = VSJoinIndexType::BRUTEFORCE;
            c.vsjoin_global_layout = VSJoinGlobalLayout::QUANTIZED;
            VSJoinLayeredWindow win(c, static_cast<size_t>(p), window_ms);
            results.push_back(runBench("x86_P" + std::to_string(p) + "_vs_bf_pdx", "vs_bf_pdx", vecs, p, window_ms,
                &oracle, nullptr,
                [&](const auto& r, size_t s, size_t w) { return win.insertAndProbe(r, s, w); },
                [&](int64_t l, int64_t r) { win.advanceWatermarks(l, r); }));
        }
        // 8. vs_bf_ivfq
        {
            auto c = makeBase(); c.algorithm = JoinAlgorithm::VSJOIN;
            c.vsjoin_global_index_type = VSJoinIndexType::IVF;
            c.vsjoin_local_index_type = VSJoinIndexType::BRUTEFORCE;
            c.vsjoin_global_layout = VSJoinGlobalLayout::QUANTIZED;
            VSJoinLayeredWindow win(c, static_cast<size_t>(p), window_ms);
            results.push_back(runBench("x86_P" + std::to_string(p) + "_vs_bf_ivfq", "vs_bf_ivfq", vecs, p, window_ms,
                &oracle, nullptr,
                [&](const auto& r, size_t s, size_t w) { return win.insertAndProbe(r, s, w); },
                [&](int64_t l, int64_t r) { win.advanceWatermarks(l, r); }));
        }
        // 9. vs_adaptive
        {
            auto c = makeBase(); c.algorithm = JoinAlgorithm::VSJOIN;
            c.vsjoin_global_index_type = VSJoinIndexType::BRUTEFORCE;
            c.vsjoin_local_index_type = VSJoinIndexType::BRUTEFORCE;
            c.vsjoin_global_layout = VSJoinGlobalLayout::ADAPTIVE;
            VSJoinLayeredWindow win(c, static_cast<size_t>(p), window_ms);
            results.push_back(runBench("x86_P" + std::to_string(p) + "_vs_adaptive", "vs_adaptive", vecs, p, window_ms,
                &oracle, nullptr,
                [&](const auto& r, size_t s, size_t w) { return win.insertAndProbe(r, s, w); },
                [&](int64_t l, int64_t r) { win.advanceWatermarks(l, r); }));
        }
    };

    runSuite(16, true);
    runSuite(8, false);
    runSuite(4, false);
    runSuite(1, false);

    std::ofstream out(argv[2]);
    out << "[\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        out << "  {\"tag\":\"" << r.tag << "\",\"method\":\"" << r.method << "\",\"p\":" << r.p
            << ",\"exec_ms\":" << r.exec_ms << ",\"tput\":" << r.tput << ",\"p99_ms\":" << r.p99_ms
            << ",\"recall\":" << r.recall << ",\"precision\":" << r.precision
            << ",\"dups\":" << (r.raw_pairs - r.unique_pairs)
            << ",\"user_s\":" << r.user_s << ",\"sys_s\":" << r.sys_s << ",\"nvcsw\":" << r.nvcsw << "}"
            << (i + 1 < results.size() ? "," : "") << "\n";
    }
    out << "]\n";
    return 0;
}
