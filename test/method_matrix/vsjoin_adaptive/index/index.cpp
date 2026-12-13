// Experimental L1 versus delayed L2. Build via index/build.sh.
#include "slab_types.h"

// Only the owner mutates and probes these posting lists. FP32 payload stays in Ring.
struct List {
    Bytes codes;
    vector<int> ids;
    int lo=0;
    float upper=0;
    void append(int i,const uint8_t* u,int k,float r){
        ids.push_back(i);codes.insert(codes.end(),u,u+k);upper=max(upper,r);
    }
    void expire(int head,int k){
        while(lo<int(ids.size())&&ids[lo]<head)++lo;
        if(lo && size_t(2*lo)>=ids.size()){
            ids.erase(ids.begin(),ids.begin()+lo);
            codes.erase(codes.begin(),codes.begin()+lo*k);
            lo=0;
            if(ids.empty())upper=0; // stale upper on partial expiry is conservative
        }
    }
};
struct Routes {
    vector<float> dist;
    vector<U> mask;
    vector<int> cell;
    Routes(int cap,int K):dist(cap*K),mask(cap),cell(cap){}
    void encode(int r,const float* x,const float* c,int d,int K,int probes){
        if(!K)return;
        float* row=dist.data()+r*K;
        array<int,64> order;
        for(int j=0;j<K;++j){
            float sum=0;
            #pragma omp simd reduction(+:sum)
            for(int h=0;h<d;++h){float z=x[h]-c[j*d+h];sum+=z*z;}
            row[j]=sqrtf(sum);order[j]=j;
        }
        cell[r]=min_element(row,row+K)-row;
        if(probes){
            if(probes<K)nth_element(order.begin(),order.begin()+probes,order.begin()+K,
                    [&](int a,int b){return row[a]<row[b];});
            U bits=0;for(int j=0;j<probes;++j)bits|=U(1)<<order[j];mask[r]=bits;
        }
    }
};
int main(int argc,char** v){
    require(argc==15,"base out n P B W stride jitter theta flip rank delay K probes");
    string base=v[1];int n=stoi(v[3]),p=stoi(v[4]),B=stoi(v[5]),W=stoi(v[6]),s=stoi(v[7]),J=stoi(v[8]);
    double th=stod(v[9]),rad=-10*log(th);
    int flip=stoi(v[10]),k=stoi(v[11]),delay=stoi(v[12]),K=stoi(v[13]),probes=stoi(v[14]);
    require(n>0&&n<=1000000&&p>=1&&p<=64&&B>0&&B<=1024&&W>=0&&W<=1000000&&J>=0&&J<=10000&&s>=1&&th>=.5&&th<=1,"args");
    require(K>=0&&K<=64&&probes>=-2&&probes<=K&&delay>=0&&(!K?probes==0:true),"mode");
    Data in[2]={{base+"_left.bin",n,1,J,12,false},{base+"_right.bin",n,s,J,13,bool(flip)}};
    int d=in[0].d;require(in[0].n==n&&d==in[1].d&&k>0&&k<=min(256,d)&&k%32==0,"shape");
    Basis basis(base,d,k);F centers(K*d);
    if(K){
        ifstream f(base+".c"+to_string(K),ios::binary);f.read((char*)centers.data(),4*K*d);require(f.good(),"centers");
        for(int j=0;j<K;j++){
            double norm=0;for(int h=0;h<d;h++)norm+=pow(double(centers[j*d+h]),2);
            require(norm<=1.0001,"pivot norm");
        }
    }
    // probes=-2 forces traversal, -1 radial shells, 0 ball, >0 approximate IVF.
    int bins=probes==-1?12:1,span=W+2*J,cap=min(n,span)+3*B,epochs=(n+B-1)/B;
    Ring ring[2]={{cap,d,k,true},{cap,d,k,true}};
    Routes meta[2]={{cap,K},{cap,K}};
    int scale=d==128?256:512;
    unsigned cr=unsigned(ceil((rad*rad+.000001)*scale*scale));
    unsigned cp=unsigned(ceil(pow(rad*1.0001+.0022,2)*65536));
    float fp=float(rad*rad+.001);
    vector<Lane> lane(p);vector<U> ends(size_t(epochs)*p),starts(epochs);U begin=ns();
    #pragma omp parallel num_threads(p)
    {
        int id=omp_get_thread_num();auto& me=lane[id];
        cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(id,&mask);
        if(omp_get_num_threads()!=p||sched_setaffinity(0,sizeof(mask),&mask))abort();
        vector<List> state[2];for(auto& z:state)z.resize(1+K*bins);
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
                meta[a].encode(r,x,centers.data(),d,K,probes>0?probes:0);me.writes+=k+d+4*K;
            }
            U wait0=ns();me.ready.store(e+1,memory_order_release);
            for(int j=1;j<p;j++)while(lane[(id+j)%p].ready.load(memory_order_acquire)<e+1)asm volatile("yield");
            me.wait+=ns()-wait0;
            // Insert R through this epoch and L only through the preceding epoch.
            for(int a:{0,1}){
                int o=1-a,h=head[o],last=a?start[o]:end[o],cut=K?max(h,last-delay):h;
                auto& q=ring[a];auto& y=ring[o];auto& lists=state[o];auto& route=meta[o];
                auto post=[&](int i){
                    int r=i%cap,j=route.cell[r];float radius=route.dist[r*K+j];
                    int b=min(bins-1,int(radius*12));
                    lists[1+j*bins+b].append(i,y.pr.data()+r*k,k,radius);me.writes+=k;
                };
                List& local=lists[0];local.expire(h,k);
                while(local.lo<int(local.ids.size())&&local.ids[local.lo]<cut)post(local.ids[local.lo++]);
                local.expire(cut,k);
                for(;cursor[o]<last;cursor[o]+=p){
                    int i=cursor[o];if(i<h)continue;
                    if(i<cut)post(i);
                    else {local.append(i,y.pr.data()+(i%cap)*k,k,0);me.writes+=k;}
                }
                for(int z=0;z<int(lists.size());++z){
                    auto& list=lists[z];if(z)list.expire(h,k);
                    int count=int(list.ids.size());if(list.lo==count||!m[a])continue;
                    int cell=(z-1)/bins;
                    auto scan=[&]<int R>(){
                        for(int i=start[a];i<end[a];++i){
                            int r=i%cap;
                            if(z && probes!=-2){
                                if(probes>0){if(!(meta[a].mask[r]&(U(1)<<cell)))continue;}
                                // Unit inputs, d<=4096. 0.002 covers both FP32 norm reductions.
                                else if(meta[a].dist[r*K+cell]>rad+list.upper+.002)continue;
                            }
                            me.pairs+=count-list.lo;
                            auto* u=q.pr.data()+r*k;
                            for(int b=list.lo;b<count;b+=32){
                                unsigned mask=0;int len=min(32,count-b);const uint8_t* v0=list.codes.data()+b*k;
                                for(int j=0;j<len;++j)mask|=unsigned(distance8(u,v0+j*k,R)<=cp)<<j;
                                while(mask){
                                    int other=list.ids[b+__builtin_ctz(mask)],j=other%cap;mask&=mask-1;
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
