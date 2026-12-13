// Exact striped Global blocks. Each lane owns positions congruent to its ID.
#include "slab_types.h"
#include "index/packed.h"

int main(int argc,char** v){
    require(argc==15,"base out n P B W stride jitter theta flip rank delay K probes");
    string base=v[1];int n=stoi(v[3]),p=stoi(v[4]),B=stoi(v[5]),W=stoi(v[6]),s=stoi(v[7]),J=stoi(v[8]);
    double th=stod(v[9]),rad=-10*log(th);
    int flip=stoi(v[10]),k=stoi(v[11]),delay=stoi(v[12]),K=stoi(v[13]),probes=stoi(v[14]);
    require(n>0&&n<=1000000&&p>=1&&p<=64&&B>0&&B<=1024&&W>=0&&W<=1000000&&J>=0&&J<=10000&&s>=1&&th>=.5&&th<=1,"args");
    require(K>=0&&K<=64&&probes>=-2&&probes<=K&&delay>=0&&(!K?probes==0:true),"mode");
    Data in[2]={{base+"_left.bin",n,1,J,12,false},{base+"_right.bin",n,s,J,13,bool(flip)}};
    int d=in[0].d;require(in[0].n==n&&d==in[1].d&&k>0&&k<=min(256,d)&&k%32==0,"shape");
    Basis basis(base,d,k);
    int span=W+2*J,cap=min(n,span)+3*B,epochs=(n+B-1)/B;
    Ring ring[2]={{cap,d,k,true},{cap,d,k,true}};
    int scale=d==128?256:512;
    unsigned cr=unsigned(ceil((rad*rad+.000001)*scale*scale));
    float fp=float(rad*rad+.001);
    require(K==0&&probes==0&&delay==0,"striped mode");
    unsigned wide=unsigned(ceil(pow((rad*1.0001+.0022)*256+sqrt(double(k)),2)));
    int slots=((cap+p-1)/p+47)/16*16;
    vector<Lane> lane(p);vector<U> ends(size_t(epochs)*p),starts(epochs);U begin=ns();
    #pragma omp parallel num_threads(p)
    {
        int id=omp_get_thread_num();auto& me=lane[id];
        cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(id,&mask);
        if(omp_get_num_threads()!=p||sched_setaffinity(0,sizeof(mask),&mask))abort();
        Packed tiles[2]={{slots,k,delay,1},{slots,k,delay,1}};
        int head[2]={},end[2]={},cursor[2]={id,id};
        for(int e=0;e<epochs;e++){
            if(!id)starts[e]=ns();
            int tick=e*B,start[2]={end[0],end[1]},m[2];
            for(int a:{0,1}){
                auto& z=in[a];
                while(head[a]<end[a]&&z.arrival[head[a]]<tick-span)++head[a];
                while(end[a]<z.n&&z.arrival[end[a]]<tick+B)++end[a];
                m[a]=end[a]-start[a];
            }
            for(int l=id;l<m[0]+m[1];l+=p){
                int a=l>=m[0],i=start[a]+l-a*m[0],r=i%cap;
                auto& z=ring[a];const float* x=in[a].x.data()+size_t(i)*d;
                memcpy(z.x.data()+size_t(r)*d,x,d*sizeof(float));z.ts[r]=in[a].ts[i];
                basis.encode(x,z.pr.data()+r*k,0,k);quantize(x,d,scale,z.raw.data()+size_t(r)*d);
                me.writes+=k+d;
            }
            U wait0=ns();me.ready.store(e+1,memory_order_release);
            for(int j=1;j<p;j++)while(lane[(id+j)%p].ready.load(memory_order_acquire)<e+1)asm volatile("yield");
            me.wait+=ns()-wait0;
            // Insert R through this epoch and L only through the preceding epoch.
            for(int a:{0,1}){
                int o=1-a,h=head[o],last=a?start[o]:end[o];
                auto& q=ring[a];auto& y=ring[o];auto& tile=tiles[o];
                // Logical positions in owner id are id, id+p, id+2p, ...
                int first=(h+p-1-id)/p,limit=(last+p-1-id)/p;
                for(;cursor[o]<last;cursor[o]+=p){
                    int i=cursor[o];if(i<h)continue;
                    int r=i%cap,l=(i/p)%slots;
                    auto* x=y.pr.data()+r*k;uint32x4_t sum={};
                    for(int t=0;t<k;t+=16){
                        auto v=vld1q_u8(x+t);sum=vdotq_u32(sum,v,v);
                        for(int u=0;u<16;u+=4)memcpy(tile.z.data()+(l/16*16)*k+(t+u)*16+(l%16)*4,x+t+u,4);
                    }
                    tile.sums[l]=vaddvq_u32(sum);me.writes+=k+4;
                }
                if(limit<=first||!m[a])continue;
                me.pairs+=U(limit-first)*m[a];
                auto scan=[&]<int R>(){
                    for(int i=start[a];i<end[a];++i){
                        int r=i%cap;auto* u=q.pr.data()+r*k;
                        uint32x4_t sum={};
                        for(int j=0;j<R;j+=16){auto v=vld1q_u8(u+j);sum=vdotq_u32(sum,v,v);}
                        unsigned qu=vaddvq_u32(sum);
                        for(int b=first/16*16;b<limit;b+=16){
                            // Mask padding, expired slots and unowned diagonal lanes before fetching payloads.
                            unsigned mask=tile.filter<R,true>(u,b%slots,qu,wide);
                            mask&=(1u<<min(16,limit-b))-1;
                            if(first>b)mask&=0xffffu<<(first-b);
                            while(mask){
                                int other=id+p*(b+__builtin_ctz(mask)),j=other%cap;mask&=mask-1;
                                if(abs(q.ts[r]-y.ts[j])>W)continue;
                                ++me.keep;
                                if(reject(q.raw.data()+size_t(r)*d,y.raw.data()+size_t(j)*d,d,cr,64))continue;
                                ++me.slow;
                                const auto* x=q.x.data()+size_t(r)*d;const auto* t=y.x.data()+size_t(j)*d;
                                if(raw_reject(x,t,d,fp))continue;
                                ++me.full;
                                if(verify(x,t,d,th))me.hits.push_back((U(1+(a?other:i))<<32)+1000000000ULL+(a?i:other));
                            }
                        }
                    }
                };
                switch(k){
                    case 32:scan.template operator()<32>();break;
                    case 128:scan.template operator()<128>();break;
                    case 192:scan.template operator()<192>();break;
                    default:abort();
                }
            }
            ends[size_t(id)*epochs+e]=ns();
        }
    }
    U elapsed=ns()-begin;vector<U> hits,lat;U pairs=0,keep=0,slow=0,full=0,wait=0,writes=0;
    for(auto& z:lane){hits.insert(hits.end(),z.hits.begin(),z.hits.end());pairs+=z.pairs;keep+=z.keep;slow+=z.slow;full+=z.full;wait+=z.wait;writes+=z.writes;}
    for(int e=0;e<epochs;e++){
        U done=0;for(int l=0;l<p;l++)done=max(done,ends[size_t(l)*epochs+e]);
        lat.push_back(done-starts[e]);
    }
    sort(hits.begin(),hits.end());sort(lat.begin(),lat.end());
    require(adjacent_find(hits.begin(),hits.end())==hits.end(),"duplicate");
    ofstream out(v[2],ios::binary);out.write((char*)hits.data(),8*hits.size());out.close();require(out.good(),"output");
    cout<<n+in[1].n<<' '<<elapsed<<' '<<lat[lat.size()*99/100]<<' '<<hits.size()<<' '<<pairs<<' '<<keep<<' '<<slow<<' '<<full<<' '<<wait<<' '<<writes<<' '<<cap<<endl;
}
