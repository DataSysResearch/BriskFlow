// Bounded two-stream replay. Inputs and harness helpers shared with the frozen control.
#include "common.h"
#include <atomic>
#include <memory>
#include <cstdlib>

// Orthonormal prefix with a checked Gram envelope. Project 8 coordinates at a time.
struct Basis {
    int d, k;
    F w;
    Basis(const string& path,int dim,int rank):d(dim),k(rank),w(size_t(d)*k) {
        if(!k)return;
        vector<double> a(w.size());
        ifstream in(path+".basis",ios::binary);
        in.read((char*)a.data(),a.size()*8); require(in.good(),"basis");
        for(int i=0;i<k;i++){
            double row=0;
            for(int j=0;j<k;j++){
                double z=0;
                #pragma omp simd reduction(+:z)
                for(int h=0;h<d;h++) z+=double(float(a[i*d+h]))*float(a[j*d+h]);
                row+=abs(z-double(i==j));
            }
            require(row<.0001,"basis envelope");
            for(int j=0;j<d;j++)w[(i/8*d+j)*8+i%8]=float(a[i*d+j]);
        }
    }
    void encode(const float* x,uint8_t* out,int from,int to)const {
        for(int i=from;i<to;i+=8){
            const float* b=w.data()+i*d;
            float32x4_t s[4]={},t[4]={};
            for(int j=0;j<d;j+=4){
                auto u=vld1q_f32(x+j);
                #define ADD(L) s[L]=vfmaq_laneq_f32(s[L],vld1q_f32(b+8*L),u,L); t[L]=vfmaq_laneq_f32(t[L],vld1q_f32(b+8*L+4),u,L)
                ADD(0); ADD(1); ADD(2); ADD(3);
                #undef ADD
                b+=32;
            }
            auto cv=[](float32x4_t* z){
                auto f=vaddq_f32(vaddq_f32(z[0],z[1]),vaddq_f32(z[2],z[3]));
                return vqmovn_s32(vcvtmq_s32_f32(vmulq_n_f32(f,256.f)));
            };
            auto z=vqmovn_s16(vcombine_s16(cv(s),cv(t)));
            vst1_u8(out+i,veor_u8(vreinterpret_u8_s8(z),vdup_n_u8(128)));
        }
    }
};
static inline void quantize(const float* x,int d,float scale,uint8_t* dst){
    for(int j=0;j<d;j+=8){
        auto a=vqmovn_s32(vcvtmq_s32_f32(vmulq_n_f32(vld1q_f32(x+j),scale)));
        auto b=vqmovn_s32(vcvtmq_s32_f32(vmulq_n_f32(vld1q_f32(x+j+4),scale)));
        vst1_u8(dst+j,veor_u8(vreinterpret_u8_s8(vqmovn_s16(vcombine_s16(a,b))),vdup_n_u8(128)));
    }
}
// Fixed size test for resident prefixes. The fallback is also used for short vectors.
static inline __attribute__((always_inline)) unsigned distance8(const uint8_t* a,const uint8_t* b,int n){
    uint32x4_t s={},t={},u={},v={};int i=0;
    for(;i+64<=n;i+=64){
        s=step16(a+i,b+i,s);t=step16(a+i+16,b+i+16,t);
        u=step16(a+i+32,b+i+32,u);v=step16(a+i+48,b+i+48,v);
    }
    if(i<n){s=step16(a+i,b+i,s);t=step16(a+i+16,b+i+16,t);}
    return vaddvq_u32(vaddq_u32(vaddq_u32(s,t),vaddq_u32(u,v)));
}
struct Ring {
    F x;Bytes raw,pr;vector<int> ts,depth,run;
    Ring(int cap,int d,int k,bool sq):x(size_t(cap)*d),raw(sq?size_t(cap)*d:0),pr(size_t(cap)*k),ts(cap),depth(cap),run(cap){}
};
#ifdef VS_PACKED
#include "index/packed.h"
#endif
struct alignas(128) Lane {
    atomic<int> ready{0};
    vector<U> hits;
    U pairs=0,keep=0,slow=0,full=0,wait=0,work=0,writes=0;
};
struct alignas(128) Cursor { atomic<int> next{0}; };

// Compare candidate depths on fresh samples. No sample may reject a production pair.
// Use one representative of each arrival cohort per worker, and an independent
// sample of the opposite stream. Both sketches are released by the same frontier.
struct alignas(128) Sample {
    uint8_t z[2][256];
    double cost=0;
    bool busy=false;
};
static int choose(const Sample* x,int p,int k,int d,unsigned limit,int visits,int prev) {
    double survive[9]={};
    for(int i=0;i<p;i++)for(int j=0;j<p;j++){
        unsigned acc=0;
        for(int r=0;r<k;r+=32){
            acc+=distance8(x[i].z[0]+r,x[j].z[1]+r,32);
            if(acc>limit)break;
            ++survive[r/32+1];
        }
    }
    // Proxy units: work for 32 encoded coordinates. The extra term charges for
    // constructing projections on both sides over their expected useful lives.
    double secondary=2.+.017*d;
    double best=secondary,old=secondary;int depth=0;
    for(int i=1;i<=k/32;i++){
        double c=i*(1.+.65*d/max(visits,1)) + secondary*survive[i]/(p*p);
        if(i*32==prev)old=c;
        if(c<best){depth=i*32;best=c;}
    }
    return best<old*.91?depth:prev;
}
int main(int argc,char** v){
    require(argc==15,"prefix output n P B W stride jitter theta flip rank tail schedule sync");
    string base=v[1],sch=v[13],sync=v[14];
    int n=stoi(v[3]),p=stoi(v[4]),B=stoi(v[5]),W=stoi(v[6]),stride=stoi(v[7]),J=stoi(v[8]);
    double th=stod(v[9]),rad=-10*log(th);
    int flip=stoi(v[10]),k=stoi(v[11]),tail=stoi(v[12]);
    require(n>=1&&n<=1000000&&p>0&&p<=64&&B>0&&B<=1024&&W>=0&&W<=1000000&&J>=0&&J<=10000&&stride>=1&&th>=.5&&th<=1,"args");
    Data in[2]={{base+"_left.bin",n,1,J,12,false},{base+"_right.bin",n,stride,J,13,bool(flip)}};
    int d=in[0].d;require(in[0].n==n&&d==in[1].d&&k>=0&&k<=min(d,256)&&k%32==0,"shape");
    if(const char* file=getenv("TRACE")){
        ofstream z(file);for(int a:{0,1})for(int i=0;i<in[a].n;i++)z<<a<<' '<<i<<' '<<in[a].arrival[i]<<' '<<in[a].ts[i]<<'\n';
    }
    Basis basis(base,d,k);
    // Separate control build preserves the code shape of the earlier sweeps.
#ifdef COMPARE_GUIDED
    const bool guided=sch=="guided";
#else
    constexpr bool guided=false;
#endif
    bool adaptive=tail==2,feedback=sch=="feedback"||guided,sq=tail!=0,stream=sync=="pipe",queue=sch=="queue";
    require((stream||sync=="bar")&&(queue||feedback||sch=="stripe"||sch=="cyclic"),"mode");
    int span=W+2*J,cap=min(n,span)+3*B,epochs=(n+B-1)/B;
#ifdef VS_PACKED
    int mode=stoi(getenv("PACK_MODE")?getenv("PACK_MODE"):"1");
    bool eager=getenv("PACK_EAGER"),cyclicTiles=getenv("PACK_CYCLIC"),rowDot=getenv("PACK_ROW");
    int only=getenv("PACK_ONLY")?stoi(getenv("PACK_ONLY")):-1;
    auto rows=[&](int a){return rowDot||(only>=0&&only!=a);};
    int age=stoi(getenv("PACK_AGE")?getenv("PACK_AGE"):"0");
    require(!adaptive&&k>0&&sq&&sch=="stripe"&&age>=0&&mode>=0&&mode<=2,"packed config");
    require((!rowDot&&only<0)||mode==1,"row dot");
    cap=(cap+63)/16*16;
    Packed pack[2]={{cap,k,age,mode},{cap,k,age,mode}};
    vector<unsigned> norm[2]={vector<unsigned>(cap),vector<unsigned>(cap)};
    unsigned wide=unsigned(ceil(pow((rad*1.0001+.0022)*256+sqrt(double(k)),2)));
#endif
    Ring ring[2]={{cap,d,k,sq},{cap,d,k,sq}};
    int scale=d==128?256:512;
    unsigned cr=unsigned(ceil((rad*rad+.000001)*scale*scale));
    // For d<=4096, k<=256 the 4-way FMA reduction's l2 error for both
    // unit inputs is bounded by 2*sqrt(k)*gamma_(d/4+2) < .0021.
    unsigned cp=unsigned(ceil(pow(rad*1.0001+.0022,2)*65536));
    float fp=float(rad*rad+.001);
    vector<Lane> lane(p);vector<Cursor> cursor(4);
    vector<Sample> sample(4*p);
    vector<int> rankLog(epochs),policyLog(epochs);
    vector<U> ends(size_t(epochs)*p),starts(epochs);bool stall=getenv("STALL")!=nullptr;U begin=ns();
    #pragma omp parallel num_threads(p)
    {
        int id=omp_get_thread_num();auto& me=lane[id];
        cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(id,&mask);
        if(omp_get_num_threads()!=p||sched_setaffinity(0,sizeof(mask),&mask))abort();
#ifdef VS_PACKED
        int previous[2]={};
#endif
        int head[2]={},end[2]={},rank=adaptive?0:k,hold=0;
        for(int e=0;e<epochs;e++){
            if(!id)starts[e]=ns();
            int tick=e*B,start[2]={end[0],end[1]},m[2];
            for(int a:{0,1}){
                auto& z=in[a];
                while(head[a]<end[a]&&z.arrival[head[a]]<tick-span)++head[a];
                while(end[a]<z.n&&z.arrival[end[a]]<tick+B)++end[a];
                m[a]=end[a]-start[a];
            }
#ifdef VS_PACKED
            for(int a:{0,1}){
                if(!eager&&!rows(a))pack[a].publish(ring[a],previous[a],start[a],head[a],cap,id,p);
                previous[a]=start[a];
            }
#endif
            bool pilot=adaptive&&e%32==0&&end[1]>head[1];
            auto* now=sample.data()+p*(e%4);
            if(pilot){
                for(int a:{0,1}){
                    int live=end[a]-head[a];
                    int i=end[a]-1-int((U(id)*live)/p);
                    basis.encode(in[a].x.data()+size_t(i)*d,now[id].z[a],0,k);
                }
            }
            int depth=rank;
            for(int l=id;l<m[0]+m[1];l+=p){
                int a=l>=m[0],i=start[a]+l-a*m[0],r=i%cap;
                auto& z=ring[a];const float* x=in[a].x.data()+size_t(i)*d;
                memcpy(z.x.data()+size_t(r)*d,x,d*sizeof(float));z.ts[r]=in[a].ts[i];
                if(depth)basis.encode(x,z.pr.data()+r*k,0,depth);
#ifdef VS_PACKED
                if(eager&&!rows(a)){
                    for(int h=0;h<k;h+=4)
                        memcpy(pack[a].z.data()+(r/16*16)*k+h*16+(r%16)*4,z.pr.data()+r*k+h,4);
                }
                if(mode){
                    uint32x4_t acc={};
                    for(int j=0;j<k;j+=16){auto u=vld1q_u8(z.pr.data()+r*k+j);acc=vdotq_u32(acc,u,u);}
                    norm[a][r]=vaddvq_u32(acc);
                    if(eager&&!rows(a))pack[a].sums[r]=norm[a][r];
                }
#endif
                if(adaptive){z.depth[r]=depth;z.run[r]=end[a];}
                if(sq)quantize(x,d,scale,z.raw.data()+size_t(r)*d);
                me.writes+=depth+(sq?d:0);
            }
            if(stall&&id==e%p&&e%3==0)for(int z=0;z<1000;z++)asm volatile("yield");
            if(id==0)cursor[e%4].next.store(0,memory_order_relaxed);
            U wait0=ns();
            // A lane may publish e+1 while another still probes e, but cannot
            // publish e+2 until every lane reached e+1. Extra ring slots protect e.
            if(stream){
                me.ready.store(e+1,memory_order_release);
                for(int j=1;j<p;j++)while(lane[(id+j)%p].ready.load(memory_order_acquire)<e+1)asm volatile("yield");
            }else{
                #pragma omp barrier
            }
            me.wait+=ns()-wait0;
            // New left owns the diagonal. New right only probes old left.
            int last[2]={end[1],start[0]},len[2]={last[0]-head[1],last[1]-head[0]};
            // Two-epoch lag ensures all feedback was published before reading.
            if(feedback&&e>=2){
                auto* past=sample.data()+p*((e-2)%4);
                double mx=0,sum=0;
                for(int i=0;i<p;i++){mx=max(mx,past[i].cost);sum+=past[i].cost;}
                if(!past[0].busy&&mx*p>1.22*sum)hold=12;
            }
            bool busy=queue||(feedback&&hold>0);
            if(hold)--hold;
            if(!id){rankLog[e]=depth;policyLog[e]=busy;}
            if(pilot){
                int l=end[0]-head[0],r=end[1]-head[1];
                double leading=double(W)/max(1,min(tick+B,W));
                int visits=int(2.*l*r/(l+r)*max(1.,leading));
                rank=choose(now,p,k,d,cp,visits,depth);
            }
            U before=me.pairs,kept=me.keep,slow=me.slow,full=me.full;
            auto scan=[&](int a,int lo,int hi){
                auto& q=ring[a];auto& y=ring[1-a];
                for(int b=lo;b<hi;){
                    int from=b%cap,count=min({32,hi-b,cap-from});
#ifdef VS_PACKED
                    auto& tile=pack[1-a];
                    bool sealed=b+16<=tile.boundary(eager?end[1-a]:start[1-a])&&count>=16&&b%16==0;
                    if(sealed)count=16;
                    else if(b%16)count=min(count,16-b%16);
#endif
                    // Each cohort records its exclusive run end at publication.
                    // Resolve the common prefix and time interior once per rectangle.
                    if(adaptive)count=min(count,y.run[from]-b);
                    const int qk=adaptive?min(depth,y.depth[from]):depth;
                    bool interior=in[a].arrival[end[a]-1]-in[1-a].arrival[b]+2*J<=W
                         &&in[1-a].arrival[b+count-1]-in[a].arrival[start[a]]+2*J<=W;
                    auto refine=[&](int i,int r,int j){
                        ++me.keep;
                        if(sq&&reject(q.raw.data()+size_t(r)*d,y.raw.data()+size_t(j)*d,d,cr,64))return;
                        ++me.slow;
                        const auto* x=q.x.data()+size_t(r)*d;
                        const auto* z=y.x.data()+size_t(j)*d;
                        if(raw_reject(x,z,d,fp))return;
                        ++me.full;
                        int other=b+j-from;
                        if(verify(x,z,d,th))me.hits.push_back((U(1+(a?other:i))<<32)+1000000000ULL+(a?i:other));
                    };
#ifdef VS_PACKED
                    if(sealed&&interior){
                        me.pairs+=U(16)*m[a];
                        auto group=[&]<int R,bool Dot>(){
                            for(int i=start[a];i<end[a];++i){
                                int r=i%cap;auto* u=q.pr.data()+r*k;
                                unsigned bits=0;
                                if(rows(1-a)){
                                    for(int j=0;j<16;j++){
                                        auto* v=y.pr.data()+(from+j)*k;uint32x4_t prod={};
                                        for(int h=0;h<R;h+=16)prod=vdotq_u32(prod,vld1q_u8(u+h),vld1q_u8(v+h));
                                        unsigned dd=norm[a][r]+norm[1-a][from+j]-2*vaddvq_u32(prod);
                                        bits|=unsigned(dd<=wide)<<j;
                                    }
                                }else bits=tile.filter<R,Dot>(u,from,norm[a][r],Dot?wide:cp);
                                while(bits){int j=__builtin_ctz(bits);bits&=bits-1;
                                    if(mode==2&&distance8(u,y.pr.data()+(from+j)*k,R)>cp)continue;
                                    refine(i,r,from+j);
                                }
                            }
                        };
                        switch(k){
                            #define GROUP(N) case N:if(mode)group.template operator()<N,true>();else group.template operator()<N,false>();break
                            GROUP(32);GROUP(64);GROUP(96);GROUP(128);GROUP(160);GROUP(192);GROUP(224);GROUP(256);
                            #undef GROUP
                            default:abort();
                        }
                        b+=count;continue;
                    }
#endif
                    if(interior&&qk){
                        me.pairs+=U(count)*m[a];
                        // Keep the common path branch-free until candidate compaction.
                        auto filter=[&]<int R>(){
                            for(int i=start[a];i<end[a];i++){
                                int r=i%cap;const uint8_t* u=q.pr.data()+r*k;
                                const uint8_t* v0=y.pr.data()+from*k;
                                unsigned mask=0;
                                for(int j=0;j<count;j++){
                                    auto level=distance8(u,v0+j*k,R?R:qk);
                                    mask|=unsigned(level<=cp)<<j;
                                }
                                while(mask){int j=__builtin_ctz(mask);mask&=mask-1;refine(i,r,from+j);}
                            }
                        };
                        switch(qk){
                            #define RANK(N) case N:filter.template operator()<N>();break
                            RANK(32);RANK(64);RANK(96);RANK(128);RANK(160);RANK(192);RANK(224);RANK(256);
                            #undef RANK
                            default:abort();
                        }
                    }else{
                        for(int i=start[a];i<end[a];i++){
                            int r=i%cap;
                            for(int j=from;j<from+count;j++){
                                if(abs(q.ts[r]-y.ts[j])>W)continue;
                                ++me.pairs;
                                if(qk&&distance8(q.pr.data()+r*k,y.pr.data()+j*k,qk)>cp)continue;
                                refine(i,r,j);
                            }
                        }
                    }
                    b+=count;
                }
            };
            if(stall&&id==(e+1)%p&&e%5==0)for(int z=0;z<3000;z++)asm volatile("yield");
            if(busy&&!guided){
                int num[2];for(int a:{0,1})num[a]=m[a]?(len[a]+31)/32:0;
                while(true){
                    int u=cursor[e%4].next.fetch_add(1,memory_order_relaxed);if(u>=num[0]+num[1])break;
                    int a=u>=num[0],lo=head[1-a]+(u-a*num[0])*32;
                    scan(a,lo,min(last[a],lo+32));
                }
            }else for(int a:{0,1})if(m[a]){
#ifdef VS_PACKED
                int first=head[1-a]/16*16,blocks=(last[a]-first+15)/16;
                if(cyclicTiles){
                    for(int b=first+16*id;b<last[a];b+=16*p)
                        scan(a,max(head[1-a],b),min(b+16,last[a]));
                    continue;
                }
                int lo=max(head[1-a],first+16*(blocks*id/p));
                int hi=min(last[a],first+16*(blocks*(id+1)/p));
                if(lo<hi)scan(a,lo,hi);
                continue;
#endif
                if(sch=="cyclic"||(guided&&busy)){
                    for(int b=head[1-a]+id*8;b<last[a];b+=p*8)scan(a,b,min(b+8,last[a]));
                }else scan(a,head[1-a]+len[a]*id/p,head[1-a]+len[a]*(id+1)/p);
            }
            if(feedback){
                now[id].cost=(me.pairs-before)*(1.+depth/32.)+(me.keep-kept)*(2.+.014*d)
                    +(me.slow-slow)*d/8.+(me.full-full)*d/2.;
                now[id].busy=busy;
            }
            ends[size_t(id)*epochs+e]=ns();
            if(!stream){
                U t=ns();
                #pragma omp barrier
                me.wait+=ns()-t;
            }
        }
    }
    U elapsed=ns()-begin;vector<U> hits,lat;U pairs=0,keep=0,slow=0,full=0,wait=0,writes=0;
    for(auto& z:lane){hits.insert(hits.end(),z.hits.begin(),z.hits.end());pairs+=z.pairs;keep+=z.keep;slow+=z.slow;full+=z.full;wait+=z.wait;writes+=z.writes;}
    for(int e=0;e<epochs;e++){
        U done=0;for(int l=0;l<p;l++)done=max(done,ends[size_t(l)*epochs+e]);
        lat.push_back(done-starts[e]);
    }
    if(const char* file=getenv("POLICY")){
        ofstream f(file);for(int e=0;e<epochs;e++)f<<e<<' '<<rankLog[e]<<' '<<policyLog[e]<<'\n';
    }
    sort(hits.begin(),hits.end());sort(lat.begin(),lat.end());
    require(adjacent_find(hits.begin(),hits.end())==hits.end(),"duplicate");
    ofstream out(v[2],ios::binary);out.write((char*)hits.data(),8*hits.size());out.close();require(out.good(),"output");
    cout<<n+in[1].n<<' '<<elapsed<<' '<<lat[lat.size()*99/100]<<' '<<hits.size()<<' '<<pairs<<' '<<keep<<' '<<slow<<' '<<full<<' '<<wait<<' '<<writes<<' '<<cap<<endl;
}
