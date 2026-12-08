#include "operator/join_operator.h"
#include "operator/utils/join_strategy_factory.h"
#include "state/shared_window_state.h"
#include "state/partitioned_window_state.h"
#include "state/two_tier_window_state.h"
#include "execution/collector.h"
#include "execution/centroid_partitioner.h"
#include "utils/metrics/native_join_breakdown.h"
#include "utils/metrics/join_metrics.h"
#include <fstream>
#include <iostream>
#include <set>
#include <deque>
#include <condition_variable>
#include <thread>
#include <atomic>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <numeric>
using namespace sageFlow;
using B=NativeJoinBreakdown;
struct Task {Response response;int side;uint64_t enqueued;size_t input;};
struct Queue {std::mutex mu;std::condition_variable cv;std::deque<Task> tasks;bool finished=false;};
std::unique_ptr<VectorRecord> make_record(uint64_t uid,int64_t ts,std::vector<float>& v){
 return std::make_unique<VectorRecord>(uid,ts,v.size(),DataType::Float32,
                                      reinterpret_cast<char*>(v.data()));
}
int main(int argc,char** argv){
 if(argc<11){std::cerr<<"dataset output method p threshold window k cold level pause_ms [global_type local_type]\n";return 2;}
 std::ifstream input(argv[1],std::ios::binary);uint32_t n,dim;input.read((char*)&n,4);input.read((char*)&dim,4);
 std::vector<std::vector<float>> vectors(n,std::vector<float>(dim));for(auto& v:vectors)input.read((char*)v.data(),dim*4);
 if(!input)throw std::runtime_error("invalid binary dataset");
 std::string method=argv[3];int p=std::stoi(argv[4]);double threshold=std::stod(argv[5]);int64_t window=std::stoll(argv[6]);
 int k=std::stoi(argv[7]);bool cold=std::stoi(argv[8]);int level=std::stoi(argv[9]);int pause_ms=std::stoi(argv[10]);
 JoinStrategyConfig c;c.algorithm=method=="shared_bf"?JoinAlgorithm::BRUTEFORCE:method=="shared_ivf"?JoinAlgorithm::IVF:method=="shared_hnsw"?JoinAlgorithm::HNSW:method=="vsjoin"?JoinAlgorithm::VSJOIN:method=="s3j"?JoinAlgorithm::S3J:JoinAlgorithm::CLUSTERED_JOIN;
 c.dimension=dim;c.similarity_threshold=threshold;c.similarity_alpha=.1;c.window_size_ms=window;c.step_size_ms=1;c.time_interval_ms=10;
 c.ivf_nlist=16;c.ivf_nprobes=4;c.ivf_rebuild_threshold=2;c.num_partitions=p;c.hdr_projected_dim=std::min<int>(8,dim);
 c.clustered_multicast_k=k;c.clustered_training_samples=32;c.enable_cold_start=cold;
 c.clustered_index_type=method=="cluster_bf"?ClusteredIndexType::BRUTEFORCE:method=="cluster_hnsw"?ClusteredIndexType::HNSW:ClusteredIndexType::IVF;
 c.vsjoin_rebuild_interval_ms=1000;c.inferDefaults();
 const auto setting=[](const char* key,int fallback){const char* v=std::getenv(key);return v?std::stoi(v):fallback;};
 const int warm_rows=setting("BRISKFLOW_REPLAY_WARM_ROWS",0);
 const int watermark_period=setting("BRISKFLOW_REPLAY_WATERMARK_PERIOD",0);
 const int seed_global=setting("BRISKFLOW_REPLAY_PREBUILD",0);
 const bool ordered_warmup=setting("BRISKFLOW_REPLAY_ORDERED_WARMUP",0);
 const bool zero_copy_join=setting("BRISKFLOW_REPLAY_ZERO_COPY_JOIN",0)!=0;
 const bool local_collector=setting("BRISKFLOW_REPLAY_LOCAL_COLLECTOR",0)!=0;
 c.use_completed_watermarks=setting("BRISKFLOW_REPLAY_SHARED_REFERENCE",0) &&
   (method=="shared_bf"||method=="shared_ivf"||method=="shared_hnsw"||method=="cluster_bf"||method=="cluster_ivf"||method=="s3j");
 c.ivf_nlist=setting("BRISKFLOW_REPLAY_IVF_NLIST",c.ivf_nlist);
 c.ivf_nprobes=setting("BRISKFLOW_REPLAY_IVF_NPROBES",c.ivf_nprobes);
 c.hnsw_m=setting("BRISKFLOW_REPLAY_HNSW_M",c.hnsw_m);
 c.hnsw_ef_construction=setting("BRISKFLOW_REPLAY_HNSW_EF_CONSTRUCTION",c.hnsw_ef_construction);
 c.hnsw_ef_search=setting("BRISKFLOW_REPLAY_HNSW_EF_SEARCH",c.hnsw_ef_search);
 c.vsjoin_rebuild_interval_ms=setting("BRISKFLOW_REPLAY_REBUILD_MS",1000);
 c.vsjoin_rebuild_threshold=setting("BRISKFLOW_REPLAY_REBUILD_COUNT",1000);
 c.vsjoin_local_shards=setting("BRISKFLOW_REPLAY_LOCAL_SHARDS",0);
 c.vsjoin_compact_threshold=setting("BRISKFLOW_REPLAY_COMPACT_THRESHOLD",0);
 c.s3j_num_centroids=setting("BRISKFLOW_REPLAY_S3J_CENTROIDS",c.s3j_num_centroids);
 if(const char* lt=std::getenv("BRISKFLOW_REPLAY_S3J_LOAD_THRESHOLD"))c.s3j_load_threshold=std::stod(lt);
 if(int cp=setting("BRISKFLOW_REPLAY_CLUSTER_PARTITIONS",0);cp>0)c.num_partitions=cp;
 if(const char* layout=std::getenv("BRISKFLOW_REPLAY_GLOBAL_LAYOUT")){
  std::string name=layout;
  if(name=="sealed")c.vsjoin_global_layout=VSJoinGlobalLayout::SEALED;
  else if(name=="quantized")c.vsjoin_global_layout=VSJoinGlobalLayout::QUANTIZED;
  else if(name=="adaptive")c.vsjoin_global_layout=VSJoinGlobalLayout::ADAPTIVE;
  else if(name!="rebuild")throw std::invalid_argument("unknown replay Global layout");
 }
 if(warm_rows<0||warm_rows>=static_cast<int>(n)||watermark_period<0)
  throw std::invalid_argument("invalid replay warmup or watermark period");
 if(argc>11)c.vsjoin_global_index_type=std::string(argv[11])=="bf"?VSJoinIndexType::BRUTEFORCE:std::string(argv[11])=="hnsw"?VSJoinIndexType::HNSW:VSJoinIndexType::IVF;
 if(argc>12)c.vsjoin_local_index_type=std::string(argv[12])=="ivf"?VSJoinIndexType::IVF:std::string(argv[12])=="hnsw"?VSJoinIndexType::HNSW:VSJoinIndexType::BRUTEFORCE;
 auto storage=std::make_shared<StorageManager>();auto cm=std::make_shared<ConcurrencyManager>(storage);
 std::unique_ptr<Function> f=std::make_unique<JoinFunction>("native-matrix",[](std::unique_ptr<VectorRecord>& l,std::unique_ptr<VectorRecord>& r){
  uint64_t ids[2]={l->uid_,r->uid_};
  return std::make_unique<VectorRecord>(l->uid_^r->uid_,std::max(l->timestamp_,r->timestamp_),2,DataType::Int64,reinterpret_cast<char*>(ids));
 },dim);
 auto* jf=dynamic_cast<JoinFunction*>(f.get());
 jf->setWindow(window,1);
 if(zero_copy_join){
  jf->setConstJoinFunc([](const VectorRecord& l,const VectorRecord& r){
   uint64_t ids[2]={l.uid_,r.uid_};
   return std::make_unique<VectorRecord>(l.uid_^r.uid_,std::max(l.timestamp_,r.timestamp_),2,DataType::Int64,reinterpret_cast<char*>(ids));
  });
 }
 B::reset(level);JoinMetrics::instance().reset();auto init_start=B::now();
 auto op=std::make_shared<JoinOperator>(f,cm,c);op->setSlots(0,1);op->open(RuntimeContext(0,p));
 uint64_t init_ns=B::now()-init_start;
 // The two upstream sides get their own native preferred partitioner, as in the graph.
 auto router_setup_start=B::now();uint64_t router_train_ns=0;
 std::array<std::unique_ptr<IPartitioner>,2> routers;
 for(auto& r:routers){r=op->getPreferredPartitioner(dim,p);if(!r)r=std::make_unique<RoundRobinPartitioner>();
  if(!cold)if(auto* centroid=dynamic_cast<CentroidPartitioner*>(r.get())){auto t=B::now();centroid->train(vectors);router_train_ns+=B::now()-t;}
 }
 uint64_t router_setup_ns=B::now()-router_setup_start;
 std::vector<std::unique_ptr<Queue>> queues;for(int i=0;i<p;++i)queues.push_back(std::make_unique<Queue>());
 std::mutex output_mu;std::set<std::pair<uint64_t,uint64_t>> pairs;uint64_t raw=0;
 std::vector<std::vector<std::pair<uint64_t,uint64_t>>> worker_pairs(p);
 Collector collector([&](std::unique_ptr<Response> response,int){B::Timer sink(B::Sink);uint64_t ids[2];std::memcpy(ids,response->record_->data_.data_.get(),16);std::lock_guard lk(output_mu);++raw;pairs.insert({ids[0],ids[1]});});collector.set_slot_size(1);
 std::vector<std::unique_ptr<Collector>> worker_collectors;
 if(local_collector){
  worker_collectors.reserve(p);
  for(int i=0;i<p;++i){
   worker_pairs[i].reserve(4096);
   auto wc=std::make_unique<Collector>([&,i](std::unique_ptr<Response> response,int){
    B::Timer sink(B::Sink);uint64_t ids[2];std::memcpy(ids,response->record_->data_.data_.get(),16);
    worker_pairs[i].emplace_back(ids[0],ids[1]);
   });
   wc->set_slot_size(1);
   worker_collectors.push_back(std::move(wc));
  }
 }
 std::atomic<bool> failed{false};
 std::atomic<uint64_t> completed{0};std::exception_ptr error;std::mutex error_mu;
 std::vector<uint64_t> submitted(2*n);
 std::vector<std::atomic<uint64_t>> finished_ns(2*n);
 std::vector<uint64_t> worker_completed(p);std::vector<std::thread> workers;
 auto started=B::now();
 for(int i=0;i<p;++i)workers.emplace_back([&,i]{
  try{for(;;){Task task;{std::unique_lock lk(queues[i]->mu);queues[i]->cv.wait(lk,[&]{return queues[i]->finished||!queues[i]->tasks.empty();});if(queues[i]->tasks.empty())break;task=std::move(queues[i]->tasks.front());queues[i]->tasks.pop_front();}
   if(level)B::record(B::QueueResidence,B::now()-task.enqueued);
   op->apply(std::move(task.response),task.side,local_collector?*worker_collectors[i]:collector,RuntimeContext(i,p));
   auto& finish=finished_ns[task.input];auto at=B::now();auto previous=finish.load(std::memory_order_relaxed);
   while(previous<at&&!finish.compare_exchange_weak(previous,at,std::memory_order_relaxed)){}
   ++worker_completed[i];++completed;
  }}catch(...){std::lock_guard lk(error_mu);error=std::current_exception();failed=true;}B::flush();
 });
 uint64_t worker_start_ns=B::now()-started;
 uint64_t enqueued=0,upstream_broadcasts=0,upstream_multicasts=0;
 uint64_t timed_start=started,prebuild_ns=0,warm_ivf_trains=0;
 const auto drain=[&]{
  while(completed.load()!=enqueued&&!failed.load())std::this_thread::yield();
 };
 for(uint32_t row=0;row<n&&!failed.load();++row){
  if(watermark_period&&row&&row%watermark_period==0){
   drain();
   if(method=="vsjoin"||c.use_completed_watermarks)op->advanceJoinWatermarks(row*10,row*10);
  }
  if(warm_rows&&row==static_cast<uint32_t>(warm_rows)){
   drain();
   if(seed_global&&method=="vsjoin"){
    auto t=B::now();op->rebuildVSJoinGlobal();prebuild_ns=B::now()-t;
   }
   warm_ivf_trains=B::slots[B::IvfRebuild].calls.load();
   timed_start=B::now();
  }
  if(pause_ms&&row==n/2){drain();std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms));}
  for(int side:{1,0}){
   const size_t input_id=2*row+side;
   submitted[input_id]=B::now();
   Response response{ResponseType::Record,make_record(side?1000000000ULL+row:row+1,row*10,vectors[row])};std::vector<size_t> targets;
   {B::Timer route(B::Route);auto first=routers[side]->partition(response,p);
    if(routers[side]->isBroadcast()){++upstream_broadcasts;for(int j=0;j<p;++j)targets.push_back(j);}
    else if(routers[side]->supportsMulticast()){targets=routers[side]->partitionMulti(response,p);if(targets.size()>1)++upstream_multicasts;}
    else targets.push_back(first);
   }
   for(auto target:targets){B::Timer enqueue(B::Enqueue);target%=p;Task task{response,side,level?B::now():0,input_id};{std::lock_guard lk(queues[target]->mu);queues[target]->tasks.push_back(std::move(task));}++enqueued;queues[target]->cv.notify_one();}
  }
  if(ordered_warmup&&row<static_cast<uint32_t>(warm_rows))drain();
 }
 for(auto& q:queues){{std::lock_guard lk(q->mu);q->finished=true;}q->cv.notify_one();}
 for(auto& t:workers)t.join();B::flush();uint64_t execution_ns=B::now()-timed_start;
 if(local_collector){for(const auto& wp:worker_pairs){raw+=wp.size();for(const auto& pr:wp)pairs.insert(pr);}}
 auto close_start=B::now();op.reset();uint64_t close_ns=B::now()-close_start;
 if(error)std::rethrow_exception(error);
 std::vector<uint64_t> latencies;
 for(size_t i=2*warm_rows;i<submitted.size();++i){
  if(finished_ns[i]<submitted[i])throw std::logic_error("missing replay completion timestamp");
  latencies.push_back(finished_ns[i]-submitted[i]);
 }
 const size_t p99=(latencies.size()*99+99)/100-1;
 std::nth_element(latencies.begin(),latencies.begin()+p99,latencies.end());
 std::ofstream binary(std::string(argv[2])+".pairs",std::ios::binary);for(auto [l,r]:pairs){binary.write((char*)&l,8);binary.write((char*)&r,8);}
 std::ofstream out(argv[2]);out<<"{\"router_setup_ns\":"<<router_setup_ns<<",\"router_train_ns\":"<<router_train_ns<<",\"worker_start_ns\":"<<worker_start_ns<<",\"execution_ns\":"<<execution_ns<<",\"input_p99_ns\":"<<latencies[p99]<<",\"prebuild_ns\":"<<prebuild_ns<<",\"warm_ivf_train_calls\":"<<warm_ivf_trains<<",\"timed_inputs\":"<<2*(n-warm_rows)<<",\"init_ns\":"<<init_ns<<",\"close_ns\":"<<close_ns<<",\"input_records\":"<<2*n<<",\"enqueued_tasks\":"<<enqueued<<",\"completed_tasks\":"<<completed<<",\"raw_pairs\":"<<raw<<",\"unique_pairs\":"<<pairs.size()<<",\"broadcast_inputs\":"<<upstream_broadcasts<<",\"multicast_inputs\":"<<upstream_multicasts<<",\"worker_completed\":[";
 for(int i=0;i<p;++i){if(i)out<<',';out<<worker_completed[i];}out<<"],\"breakdown\":{";
 for(int i=0;i<B::Count;++i){if(i)out<<',';out<<'"'<<B::names[i]<<"\":{\"calls\":"<<B::slots[i].calls.load()<<",\"total_ns\":"<<B::slots[i].ns.load()<<'}';}
 out<<"},\"legacy\":{";
 auto& m=JoinMetrics::instance();
 #define LEGACY(name) out<<'"'<<#name<<"\":"<<m.name.load()<<',';
 LEGACY(window_insert_ns)LEGACY(index_insert_ns)LEGACY(expire_ns)LEGACY(candidate_fetch_ns)LEGACY(similarity_ns)LEGACY(join_function_ns)LEGACY(emit_ns)LEGACY(lock_wait_ns)LEGACY(apply_processing_ns)LEGACY(apply_processing_count)LEGACY(total_records_left)LEGACY(total_records_right)
 out<<"\"total_emits\":"<<m.total_emits.load()<<"}}\n";
}
