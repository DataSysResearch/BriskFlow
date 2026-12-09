#include "operator/join_operator.h"

#include "execution/collector.h"
#include "operator/join_operator_methods/vsjoin_components/layered_window.h"
#include "operator/join_operator_methods/shared_join_window.h"
#include "operator/join_operator_methods/partitioned_join_window.h"
#include "operator/join_metrics.h"
#include "utils/metrics/native_join_breakdown.h"

namespace sageFlow {

void JoinOperator::advanceJoinWatermarks(int64_t left, int64_t right) {
    if (shared_join_) {
        shared_join_->advanceWatermarks(left, right);
    } else if (partitioned_join_) {
        partitioned_join_->advanceWatermarks(left, right);
    } else {
        advanceVSJoinWatermarks(left, right);
    }
}

void JoinOperator::advanceVSJoinWatermarks(int64_t left, int64_t right) {
    if (!vsjoin_) {
        throw std::logic_error("watermarks require an open VSJoin operator");
    }
    vsjoin_->advanceWatermarks(left, right);
}

bool JoinOperator::rebuildVSJoinGlobal() {
    if (!vsjoin_) {
        throw std::logic_error("Global rebuild requires an open VSJoin operator");
    }
    return vsjoin_->rebuild();
}

void JoinOperator::applyRecordWindowJoin(Response&& input, int slot, Collector& collector,
                              const RuntimeContext& context, uint64_t apply_enter_ns) {
    if (slot != left_slot_id_ && slot != right_slot_id_) {
        throw std::invalid_argument("invalid join input slot");
    }
    const bool left = slot == left_slot_id_;
    VSJoinLayeredWindow::Record record(std::move(input.record_));
    auto& metrics = JoinMetrics::instance();
    metrics_increment(left ? metrics.total_records_left : metrics.total_records_right);

    VSJoinLayeredWindow::Matches matches;
    {
        MetricsTimer query(metrics.candidate_fetch_ns);
        const size_t side = left ? 0 : 1;
        matches = vsjoin_ ? vsjoin_->insertAndProbe(record, side, context.getSubtaskIndex() % vsjoin_->localOwners())
                          : (partitioned_join_ ? partitioned_join_->insertAndProbe(record, side)
                                               : shared_join_->insertAndProbe(record, side));
    }
    metrics_increment(metrics.window_insert_count);

    std::vector<std::unique_ptr<VectorRecord>> outputs;
    outputs.reserve(matches.size());
    const bool use_const_join = join_func_->hasConstJoinFunc();
    if (!matches.empty()) {
        if (use_const_join) {
            NativeJoinBreakdown::Timer timer(NativeJoinBreakdown::JoinFunction);
            MetricsTimer invoke(metrics.join_function_ns);
            for (const auto& candidate : matches) {
                auto out = join_func_->ExecuteConst(left ? *record : *candidate, left ? *candidate : *record);
                if (out) {
                    outputs.push_back(std::move(out));
                }
            }
#ifdef SAGEFLOW_ENABLE_METRICS
            metrics.join_function_count.fetch_add(matches.size(), std::memory_order_relaxed);
#endif
        } else {
            for (const auto& candidate : matches) {
                Response lhs, rhs;
                {
                    NativeJoinBreakdown::Timer timer(NativeJoinBreakdown::FilterCopy);
                    lhs = Response{ResponseType::Record, std::make_unique<VectorRecord>(left ? *record : *candidate)};
                    rhs = Response{ResponseType::Record, std::make_unique<VectorRecord>(left ? *candidate : *record)};
                }
                NativeJoinBreakdown::Timer timer(NativeJoinBreakdown::JoinFunction);
                MetricsTimer invoke(metrics.join_function_ns);
                auto result = join_func_->Execute(lhs, rhs);
                if (result.record_) {
                    outputs.push_back(std::move(result.record_));
                }
            }
#ifdef SAGEFLOW_ENABLE_METRICS
            metrics.join_function_count.fetch_add(matches.size(), std::memory_order_relaxed);
#endif
        }
    }
    if (!outputs.empty()) {
        NativeJoinBreakdown::Timer timer(NativeJoinBreakdown::Emit);
        MetricsTimer emit(metrics.emit_ns);
        const size_t emitted = outputs.size();
        for (auto& output : outputs) {
            collector.collect(std::make_unique<Response>(ResponseType::Record, std::move(output)),
                              left_slot_id_);
        }
#ifdef SAGEFLOW_ENABLE_METRICS
        metrics.total_emits.fetch_add(emitted, std::memory_order_relaxed);
        metrics.emit_count.fetch_add(emitted, std::memory_order_relaxed);
        if (apply_enter_ns > 0) {
            const uint64_t latency = ScopedAccumulateAtomic::now_ns() - apply_enter_ns;
            metrics.e2e_latency_ns.fetch_add(latency * emitted, std::memory_order_relaxed);
            metrics.e2e_latency_count.fetch_add(emitted, std::memory_order_relaxed);
            metrics.recordE2ELatencySample(latency);
        }
#endif
    }
    metrics_increment(left ? metrics.window_records_left_completed : metrics.window_records_right_completed);
}

}  // namespace sageFlow
