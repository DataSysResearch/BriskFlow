#include "operator/utils/join_strategy_factory.h"
#include "operator/join_operator.h"
#include "execution/centroid_partitioner.h"
#include "state/partitioned_window_state.h"
#include <iostream>
#include <cmath>
#include <cstring>
using namespace sageFlow;
std::unique_ptr<VectorRecord> rec(uint64_t uid,float x){auto* b=new char[2*sizeof(float)]{};std::memcpy(b,&x,4);return std::make_unique<VectorRecord>(uid,0,2,DataType::Float32,b);}
int main(){
 for(auto a:{JoinAlgorithm::CLUSTERED_JOIN,JoinAlgorithm::VSJOIN}){
  JoinStrategyConfig c;c.algorithm=a;c.dimension=2;c.hdr_projected_dim=1;c.num_partitions=4;c.ivf_nlist=4;c.ivf_nprobes=4;c.inferDefaults();
  auto sm=std::make_shared<StorageManager>();auto cm=std::make_shared<ConcurrencyManager>(sm);auto parts=JoinStrategyFactory::create(c,cm,4);
  std::cout<<"CONTRACT algorithm="<<toString(a)<<" shared_pair_ids="<<parts.left_index_id<<","<<parts.right_index_id<<" partitioned_wrapper="<<(parts.left_index_id>=0?cm->isPartitionedIndex(parts.left_index_id):false)<<" locals="<<parts.local_left_ids.size()<<","<<parts.local_right_ids.size()<<" global_ids="<<parts.global_left_id<<","<<parts.global_right_id<<" factory_router="<<typeid(*parts.partitioner).name()<<"\n";
  std::unique_ptr<Function> fn=std::make_unique<JoinFunction>("probe",2);dynamic_cast<JoinFunction*>(fn.get())->setWindow(10000,1);auto op=std::make_shared<JoinOperator>(fn,cm,c);auto upstream=op->getPreferredPartitioner(2,4);std::cout<<"CONTRACT upstream_router="<<(upstream?typeid(*upstream).name():"roundrobin")<<"\n";
 }
 auto sm=std::make_shared<StorageManager>();auto cm=std::make_shared<ConcurrencyManager>(sm);
 IVFParameters params;params.nlist=1;params.nprobes=1;int index=cm->create_index("threshold",IndexType::IVF,2,params);cm->insert(index,rec(1,0));
 float radius=std::nextafter(float(-std::log(.9)/.1),0.0f);double score=std::exp(-.1*double(radius));std::cout.precision(17);std::cout<<"BOUNDARY oracle_score="<<score<<" threshold=0.9 exact_ge="<<(score>=.9)<<" index_hits="<<cm->query_for_join(index,*rec(2,radius),.9,.1).size()<<"\n";
}
