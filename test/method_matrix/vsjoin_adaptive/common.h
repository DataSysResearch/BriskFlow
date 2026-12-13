// Experimental two-stream replay, AArch64 NEON dot-product. No BLAS or matrix-matrix operations.
#include <arm_neon.h>
#include <omp.h>
#include <sched.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <array>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using U=uint64_t;
using F=vector<float>;
using Bytes=vector<uint8_t>;
static U ns(){return chrono::duration_cast<chrono::nanoseconds>(chrono::steady_clock::now().time_since_epoch()).count();}
static void require(bool b,const char* msg){if(!b)throw runtime_error(msg);}
struct Data {
    int n,d; F x; vector<int> arrival,ts;
    Data(string path,int limit,int stride,int jitter,int seed,bool flip){
        ifstream f(path,ios::binary);f.read((char*)&n,4);f.read((char*)&d,4);
        require(f.good()&&n>0&&d>0&&d<=4096&&d%32==0,"malformed input");
        mt19937 rng(seed);uniform_int_distribution<int>delta(-jitter,jitter);
        for(int i=0;i<limit && int(arrival.size())<n;i++){
            int step=flip && i>=limit/2?1:stride;
            if(i%step)continue;
            arrival.push_back(i);ts.push_back(i+delta(rng));
        }
        n=arrival.size();x.resize(size_t(n)*d);f.read((char*)x.data(),4*x.size());require(f.good(),"short input");
        for(int i=0;i<n;i++){
            const float* v=x.data()+size_t(i)*d;double norm=0;
            for(int j=0;j<d;j++)norm+=double(v[j])*v[j];
            require(norm<=1.0001,"non-normalized row");
        }
    }
};
// Absolute difference of floor codes minus one yields a lower bound even after monotone clipping.
static inline uint8_t code(double x,int scale){return uint8_t(clamp(int(floor(x*scale))+128,0,255));}
static inline uint32x4_t step16(const uint8_t* a,const uint8_t* b,uint32x4_t sum){
    uint8x16_t diff=vqsubq_u8(vabdq_u8(vld1q_u8(a),vld1q_u8(b)),vdupq_n_u8(1));
    return vdotq_u32(sum,diff,diff);
}
static inline bool reject(const uint8_t* a,const uint8_t* b,int k,uint32_t cap,int chunk){
    auto s=vdupq_n_u32(0),t=s;
    for(int h=0;h<k;h+=chunk){
        for(int j=h;j<min(k,h+chunk);j+=32){s=step16(a+j,b+j,s);t=step16(a+j+16,b+j+16,t);}
        if(vaddvq_u32(vaddq_u32(s,t))>cap)return true;
    }
    return false;
}
static inline bool raw_reject(const float* a,const float* b,int d,float cap){
    float32x4_t s=vdupq_n_f32(0),t=s;
    for(int h=0;h<d;h+=64){
        for(int j=h;j<min(h+64,d);j+=8){
            auto u=vsubq_f32(vld1q_f32(a+j),vld1q_f32(b+j));
            auto v=vsubq_f32(vld1q_f32(a+j+4),vld1q_f32(b+j+4));
            s=vfmaq_f32(s,u,u);t=vfmaq_f32(t,v,v);
        }
        if(vaddvq_f32(vaddq_f32(s,t))>cap)return true;
    }
    return false;
}
static inline bool verify(const float* a,const float* b,int d,double th){
    double sum=0;for(int j=0;j<d;j++){double diff=double(a[j])-b[j];sum+=diff*diff;}
    return exp(-.1*sqrt(sum))>=th;
}
