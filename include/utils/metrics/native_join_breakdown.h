#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
namespace sageFlow {
// Diagnostic instrumentation of the existing JoinOperator strategies. No strategy
// implementation is replaced. One configuration per process; reset before open().
struct NativeJoinBreakdown {
 enum Stage { Apply,WindowInsert,WindowExpire,IndexInsert,IndexErase,StateSnapshot,
 CandidateFetch,LocalQuery,GlobalQuery,UidResolve,Distance,FilterCopy,JoinFunction,Emit,
 ReadAcquire,ReadHold,WriteAcquire,WriteHold,IvfRebuildAcquire,IvfRebuildHold,IvfRebuild,
 IvfQueryAcquire,IvfQueryHold,IvfListAcquire,IvfListHold,IvfCvWait,StorageLookup,
 StorageInsert,StorageErase,RebuildSnapshot,RebuildBuild,RebuildPublish,InternalRoute,
 Route,Enqueue,QueueResidence,Sink,VSLocalComparisons,VSGlobalComparisons,VSEvicted,
 SharedComparisons,SharedReadAcquire,SharedWriteAcquire,SharedEvicted,SharedIVFProbedLists,VSGlobalBuildRecords,VSGlobalFrozenRanges,VSGlobalBoundChecks,VSGlobalBoundRejects,Count };
 static constexpr std::array<const char*,Count> names={"apply","window_insert","window_expire",
 "index_insert","index_erase","state_snapshot","candidate_fetch","local_query","global_query",
 "uid_resolve","distance_all","window_filter_and_copy","join_function","emit",
 "join_read_acquire","join_read_hold","join_write_acquire","join_write_hold",
 "ivf_rebuild_acquire","ivf_rebuild_hold","ivf_rebuild","ivf_query_acquire","ivf_query_hold",
 "ivf_list_acquire","ivf_list_hold","ivf_cv_wait","storage_lookup","storage_insert","storage_erase",
 "global_rebuild_snapshot","global_rebuild_build","global_rebuild_publish","vs_internal_route",
 "upstream_route","enqueue","queue_residence","sink_collect",
 "vs_local_comparisons","vs_global_comparisons","vs_evicted_records",
 "shared_comparisons","shared_read_acquire","shared_write_acquire","shared_evicted_records",
 "shared_ivf_probed_lists","vs_global_build_records","vs_global_frozen_ranges",
 "vs_global_bound_checks","vs_global_bound_rejects"};
 struct Slot {std::atomic<uint64_t> ns{0},calls{0};};
 static std::array<Slot,Count> slots;
 inline static int level=0;
 inline static thread_local uint64_t distance_ns=0,distance_calls=0;
 static uint64_t now(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
 static void record(Stage s,uint64_t ns,uint64_t n=1){
  if(!level)return;
  if(s==Distance){distance_ns+=ns;distance_calls+=n;return;}
  slots[s].ns.fetch_add(ns,std::memory_order_relaxed);slots[s].calls.fetch_add(n,std::memory_order_relaxed);
 }
 static void flush(){if(distance_calls){slots[Distance].ns.fetch_add(distance_ns,std::memory_order_relaxed);slots[Distance].calls.fetch_add(distance_calls,std::memory_order_relaxed);distance_ns=distance_calls=0;}}
 static void reset(int l){level=l;for(auto& s:slots){s.ns=0;s.calls=0;}distance_ns=distance_calls=0;}
 struct Timer {
  Stage stage;bool on,paused=false;uint64_t start=0,elapsed=0;
  Timer(Stage s):stage(s),on(level>0&&(s!=Distance||level>1)){if(on)start=now();}
  void pause(){if(on&&!paused){elapsed+=now()-start;paused=true;}}
  void resume(){if(on&&paused){start=now();paused=false;}}
  ~Timer(){if(on){if(!paused)elapsed+=now()-start;record(stage,elapsed);if(stage==Apply||stage==Route||stage==RebuildBuild)flush();}}
 };
};
inline std::array<NativeJoinBreakdown::Slot,NativeJoinBreakdown::Count> NativeJoinBreakdown::slots{};
} // namespace sageFlow
