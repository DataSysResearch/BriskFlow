#include "utils/metrics/native_join_breakdown.h"
#include <cassert>
#include <thread>
#include <iostream>
#include <future>
#include <shared_mutex>
using B=sageFlow::NativeJoinBreakdown;
int main(){
 B::reset(2);B::record(B::CandidateFetch,123,2);B::record(B::CandidateFetch,456,3);
 assert(B::slots[B::CandidateFetch].ns==579&&B::slots[B::CandidateFetch].calls==5);
 B::reset(0);{B::Timer t(B::Apply);}assert(B::slots[B::Apply].calls==0);
 B::reset(1);{B::Timer t(B::Distance);}B::flush();assert(B::slots[B::Distance].calls==0);
 B::reset(2);
 std::thread a([]{for(int i=0;i<10000;++i){B::record(B::Distance,7);B::record(B::IndexInsert,3);}B::flush();});
 std::thread b([]{for(int i=0;i<10000;++i){B::record(B::Distance,11);B::record(B::IndexInsert,4);}B::flush();});a.join();b.join();
 assert(B::slots[B::Distance].calls==20000&&B::slots[B::Distance].ns==180000);
 assert(B::slots[B::IndexInsert].calls==20000&&B::slots[B::IndexInsert].ns==70000);
 B::reset(1);uint64_t span=0;{B::Timer t(B::Apply);auto s=B::now();t.pause();std::this_thread::sleep_for(std::chrono::milliseconds(25));span=B::now()-s;t.resume();}
 assert(B::slots[B::Apply].ns+15000000<span);
 B::reset(1);std::shared_mutex mu;std::promise<void> held,attempt;
 std::thread reader([&]{std::shared_lock lock(mu);B::Timer hold(B::ReadHold);held.set_value();attempt.get_future().wait();std::this_thread::sleep_for(std::chrono::milliseconds(35));});
 held.get_future().wait();attempt.set_value();auto begin=B::now();
 {std::unique_lock lock(mu);B::record(B::WriteAcquire,B::now()-begin);B::Timer hold(B::WriteHold);}
 reader.join();assert(B::slots[B::WriteAcquire].ns>=20000000&&B::slots[B::ReadHold].ns>=20000000);
 std::cout<<"native metric exact counters, off/coarse/detail, concurrent TLS flush and pause exclusion passed\n";
}
