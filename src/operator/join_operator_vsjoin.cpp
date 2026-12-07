#include "operator/join_operator.h"

#include "execution/collector.h"
#include "operator/join_operator_methods/vsjoin_components/layered_window.h"
#include "operator/join_operator_methods/shared_join_window.h"
#include "operator/join_metrics.h"
#include "utils/metrics/native_join_breakdown.h"

namespace sageFlow {

void JoinOperator::advanceJoinWatermarks(int64_t left, int64_t right) {
    if (shared_join_) {
        shared_join_->advanceWatermarks(left, right);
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
                          : shared_join_->insertAndProbe(record, side);
    }
    metrics_increment(metrics.window_insert_count);

    std::vector<std::unique_ptr<VectorRecord>> outputs;
    outputs.reserve(matches.size());
    const bool use_const_join = join_func_->hasConstJoinFunc();
    for (const auto& candidate : matches) {
        if (use_const_join) {
            NativeJoinBreakdown::Timer timer(NativeJoinBreakdown::JoinFunction);
            MetricsTimer invoke(metrics.join_function_ns);
            metrics_increment(metrics.join_function_count);
            auto out = join_func_->ExecuteConst(left ? *record : *candidate, left ? *candidate : *record);
            if (out) {
                outputs.push_back(std::move(out));
            }
            continue;
        }
        Response lhs, rhs;
        {
            NativeJoinBreakdown::Timer timer(NativeJoinBreakdown::FilterCopy);
            lhs = Response{ResponseType::Record, std::make_unique<VectorRecord>(left ? *record : *candidate)};
            rhs = Response{ResponseType::Record, std::make_unique<VectorRecord>(left ? *candidate : *record)};
        }
        NativeJoinBreakdown::Timer timer(NativeJoinBreakdown::JoinFunction);
        MetricsTimer invoke(metrics.join_function_ns);
        metrics_increment(metrics.join_function_count);
        auto result = join_func_->Execute(lhs, rhs);
        if (result.record_) {
            outputs.push_back(std::move(result.record_));
        }
    }
    NativeJoinBreakdown::Timer timer(NativeJoinBreakdown::Emit);
    MetricsTimer emit(metrics.emit_ns);
    for (auto& output : outputs) {
        collector.collect(std::make_unique<Response>(ResponseType::Record, std::move(output)),
                          left_slot_id_);
        metrics_increment(metrics.total_emits);
        metrics_increment(metrics.emit_count);
        metrics_record_e2e_latency(apply_enter_ns);
    }
    metrics_increment(left ? metrics.window_records_left_completed : metrics.window_records_right_completed);
}

}  // namespace sageFlow
