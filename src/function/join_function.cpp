#include "function/join_function.h"
#include "utils/logger.h"

sageFlow::JoinFunction::JoinFunction(std::string name, int dim) : Function(std::move(name), FunctionType::Join), dim_(dim) {}

sageFlow::JoinFunction::JoinFunction(std::string name, JoinFunc join_func, int dim) :
  Function(std::move(name), FunctionType::Join), join_func_(std::move(join_func)), dim_(dim) {}

// TODO : 确定这个滑动窗口的步长
// 目前是 window / 4
sageFlow::JoinFunction::JoinFunction(std::string name, JoinFunc join_func, int64_t time_window, int dim)
    : Function(std::move(name), FunctionType::Join), 
    windowL (time_window, time_window / 4), windowR(time_window, time_window / 4),
    threadSafeWindowL(time_window, time_window / 4), threadSafeWindowR(time_window, time_window / 4),
    join_func_(std::move(join_func)), dim_(dim) {}

auto sageFlow::JoinFunction::Execute(Response& left, Response& right) -> Response {
  if (left.type_ == ResponseType::Record && right.type_ == ResponseType::Record) {
    auto left_record = std::move(left.record_);
    auto right_record = std::move(right.record_);
    try {
      if (!join_func_) return {};
      // 正确调用 join_func_，由其产出新的结果
      auto out = join_func_(left_record, right_record);
      if (out) return Response{ResponseType::Record, std::move(out)};
    } catch (const std::exception& e) {
            SAGEFLOW_LOG_ERROR("JOIN_FUNC", "left_dim={} right_dim={} left_uid={} right_uid={} what={} ",
                            (left_record ? left_record->data_.dim_ : -1),
                            (right_record ? right_record->data_.dim_ : -1),
                            (left_record ? left_record->uid_ : 0),
                            (right_record ? right_record->uid_ : 0),
                            e.what());
      throw;
    }
  }
  return {};
}

auto sageFlow::JoinFunction::getDim() const -> int { return dim_; }

auto sageFlow::JoinFunction::setJoinFunc(JoinFunc join_func) -> void { join_func_ = std::move(join_func); }

auto sageFlow::JoinFunction::getOtherStream() -> std::shared_ptr<Stream>& { return other_stream_; }

auto sageFlow::JoinFunction::setOtherStream(std::shared_ptr<Stream> other_plan) -> void {
  other_stream_ = std::move(other_plan);
}

auto sageFlow::JoinFunction::setWindow(int64_t windowsize, int64_t stepsize) -> void { 
  windowL.setWindow(windowsize, stepsize);
  windowR.setWindow(windowsize, stepsize);
  threadSafeWindowL.setWindow(windowsize, stepsize);
  threadSafeWindowR.setWindow(windowsize, stepsize);
}

auto sageFlow::JoinFunction::getWindowSize() const -> int64_t {
  return threadSafeWindowL.getWindowSize();
}

auto sageFlow::JoinFunction::getStepSize() const -> int64_t {
  return threadSafeWindowL.getStepSize();
}
auto sageFlow::JoinFunction::setConstJoinFunc(ConstJoinFunc join_func) -> void {
  const_join_func_ = std::move(join_func);
}

auto sageFlow::JoinFunction::hasConstJoinFunc() const -> bool {
  return static_cast<bool>(const_join_func_);
}

auto sageFlow::JoinFunction::ExecuteConst(const VectorRecord& left, const VectorRecord& right)
    -> std::unique_ptr<VectorRecord> {
  if (!const_join_func_) return nullptr;
  return const_join_func_(left, right);
}
