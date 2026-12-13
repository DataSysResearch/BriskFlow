#include "common.h"
// Per-arrival projection. FP64 reduction, no batch linear algebra. Basis checked outside service time.
static void project(const float* x,const double* basis,int k,int d,uint8_t* dst){
    for(int i=0;i<k;i++){
        const auto v=basis+size_t(i)*d;double sum=0;
        #pragma omp simd reduction(+:sum)
        for(int j=0;j<d;j++)sum+=double(x[j])*v[j];
        dst[i]=code(sum,256);
    }
}
struct Window {
    int cap,d,k;F x;Bytes raw,pr,valid;vector<int> time;
    Window(int c,int dim,int rank,bool use_raw):cap(c),d(dim),k(rank),x(size_t(c)*d),raw(use_raw?size_t(c)*d:0),pr(size_t(c)*k),valid(c),time(c){}
    float* row(int id){return x.data()+size_t(id)*d;}
};
struct alignas(128) Lane {vector<U> hits;U cells=0,low=0,fp=0,encoded=0,used=0;};
int main(int argc,char** av){
    require(argc==16,"cross prefix output n rank mode P B Wticks right_stride jitter theta scheduling gate flip rate");
    string base=av[1],mode=av[5],sch=av[12];int n=stoi(av[3]),k=stoi(av[4]),p=stoi(av[6]),B=stoi(av[7]),w=stoi(av[8]),stride=stoi(av[9]),jitter=stoi(av[10]);
    const double theta=stod(av[11]),radius=-10*log(theta);int gate=stoi(av[13]),flip=stoi(av[14]),rate=stoi(av[15]);
    require(n>0&&n<=1000000&&p>0&&p<=128&&B>=1&&B<=1024&&w>=0&&w<=1000000&&stride>=1&&jitter>=0&&jitter<=10000&&theta>=.5&&theta<=1&&rate>=0,"args");
    Data src[2]={{base+"_left.bin",n,1,jitter,12,false},{base+"_right.bin",n,stride,jitter,13,bool(flip)}};
    if(const char* path=getenv("CROSS_TRACE")){
        ofstream log(path);for(int side:{0,1})for(int i=0;i<src[side].n;i++)log<<side<<' '<<i<<' '<<src[side].arrival[i]<<' '<<src[side].ts[i]<<'\n';
    }
    int d=src[0].d;require(src[0].n==n&&d==src[1].d,"source mismatch");
    bool adaptive=mode=="single"||mode=="joint";
    bool ordered=mode=="order"||mode=="local"||mode=="packed"||mode=="identity"||mode=="pay";
    bool packed=mode=="packed"||mode=="identity"||mode=="pay";
    bool plain=mode=="fp",sq=mode=="sq"||ordered||adaptive,mixed=mode=="gate",use_raw=sq||mixed;
    int front=ordered?k:0;
    require(!ordered||(front>0&&front<=d&&front%32==0),"front");
    vector<int> order(d);iota(order.begin(),order.end(),0);
    if(ordered&&mode!="identity"){
        ifstream fi(base+(mode=="local"?".local":".order"),ios::binary);fi.read((char*)order.data(),4*d);
        auto tmp=order;sort(tmp.begin(),tmp.end());require(fi.good(),"permutation file");
        for(int j=0;j<d;j++) require(tmp[j]==j,"permutation");
    }
    require(plain||sq||mixed||mode=="proj"||mode=="early","mode");
    if(plain||sq)k=0;else require(k>0&&k<=d&&k%32==0,"rank");
    vector<double> basis(size_t(k)*d);
    if(k){
        ifstream f(base+".basis",ios::binary);f.read((char*)basis.data(),basis.size()*8);require(f.good(),"basis read");
        for(int i=0;i<k;i++){
            double row=0;
            for(int j=0;j<k;j++){
                double s=0;
                #pragma omp simd reduction(+:s)
                for(int l=0;l<d;l++)s+=basis[i*d+l]*basis[j*d+l];
                row+=abs(s-(i==j));
            }
            require(row<1.e-7,"Gram check");
        }
    }
    int span=w+2*jitter,cap=((min(span,n)+B-1)/B+2)*B;
    Window st[2]={{cap,d,k,use_raw},{cap,d,k,use_raw}};
    const int raw_scale=d==128?256:512;
    auto bound=[&](int s){return uint32_t(ceil((radius*radius+1.e-6)*s*s));};
    uint32_t cr=bound(raw_scale),cp=bound(256);float fp_limit=radius*radius+.001;
    vector<Lane> lanes(p);vector<U> latency;latency.reserve(n+src[1].n);
    const bool dynamic=sch=="dynamic", query=sch=="query";
    const bool grid=sch=="grid",stripe=sch=="stripe";
    require(query||dynamic||sch=="owner"||grid||stripe,"schedule");
    omp_set_schedule(dynamic?omp_sched_dynamic:omp_sched_static,1);
    int tile=32,chunk=mode=="early"?64:max(k,32);U begin=ns();
    #pragma omp parallel num_threads(p)
    {
        int tid=omp_get_thread_num();auto& lane=lanes[tid];
        cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(tid,&mask);
        if(omp_get_num_threads()!=p||sched_setaffinity(0,sizeof(mask),&mask))abort();
        int head[2]={},end[2]={};double dens[2]={1,1};
        for(int tick=0;tick<n;tick+=B){
            int start[2]={end[0],end[1]},m[2];
            for(int a:{0,1}){
                auto& z=src[a];
                while(head[a]<end[a]&&z.arrival[head[a]]<tick-span)head[a]++;
                while(end[a]<z.n&&z.arrival[end[a]]<tick+B)end[a]++;
                m[a]=end[a]-start[a];if(end[a]-head[a]>cap)abort();
                dens[a]=.875*dens[a]+.125*double(m[a])/min(B,n-tick);
            }
            if(rate){U ready=begin+U(end[0]+end[1]-1)*1000000000ULL/rate;while(ns()<ready)asm volatile("yield");}
            U t0=ns();
            #pragma omp for schedule(static)
            for(int u=0;u<m[0]+m[1];u++){
                int a=u>=m[0],id=start[a]+u-a*m[0],h=id%cap;
                Window& dst=st[a];float* x=dst.row(h);
                memcpy(x,src[a].x.data()+size_t(id)*d,d*4);dst.time[h]=src[a].ts[id];
                if(ordered){
                    auto ptr=dst.raw.data()+(packed?size_t(h)*front:size_t(h)*d);
                    for(int l=0;l<front;l++) ptr[l]=code(x[order[l]],raw_scale);
                    if(packed)ptr=dst.raw.data()+size_t(cap)*front+size_t(h)*(d-front);
                    else ptr+=front;
                    // A short-lived state can defer writing its suffix. Never skip its exact check.
                    if(mode!="pay"||w*dens[1-a]>=gate){
                        for(int l=front;l<d;l++)ptr[l-front]=code(x[order[l]],raw_scale);
                        dst.valid[h]=1;++lane.encoded;
                    }else dst.valid[h]=0;
                }else if(use_raw&&!adaptive)for(int l=0;l<d;l++)dst.raw[size_t(h)*d+l]=code(x[l],raw_scale);
                // Amortize across queries now and future probes before the opposite watermark passes.
                int other=1-a;double visits=(end[other]-head[other])+w*dens[other];
                if(!ordered)dst.valid[h]=k&&(!mixed||visits>=gate);
                if(adaptive){
                    // Marginal comparison opportunities now plus future probes estimated by EWMA.
                    // Joint pricing shares pair cost between both input streams, without requiring
                    // a future tick. An unencoded endpoint forces a full-precision scan.
                    double r0=end[1]-head[1]+w*dens[1],r1=end[0]-head[0]+w*dens[0];
                    double joint=(dens[0]*r0+dens[1]*r1)/(2*(dens[0]+dens[1]));
                    dst.valid[h]=(mode=="joint"?joint:visits*.5)>=gate;
                    if(dst.valid[h]){
                        for(int l=0;l<d;l++)dst.raw[size_t(h)*d+l]=code(x[l],raw_scale);
                        ++lane.encoded;
                    }
                }
                if(k&&dst.valid[h]){project(x,basis.data(),k,d,dst.pr.data()+size_t(h)*k);lane.encoded++;}
            }
            auto scan=[&](int a,int i,int lo,int hi){
                Window& q=st[a];Window& y=st[1-a];int iq=i%cap;auto x=q.row(iq);
                for(int j=lo;j<hi;){
                    int h=j%cap,len=min(hi-j,cap-h);
                    for(int l=0;l<len;l++){
                        int r=h+l;
                        if(abs(q.time[iq]-y.time[r])>w)continue;
                        ++lane.cells;
                        if(!plain&&(!adaptive||(q.valid[iq]&&y.valid[r]))){
                            if(adaptive)++lane.used;
                            if(ordered){
                                size_t step=packed?front:d;
                                auto u=q.raw.data()+size_t(iq)*step,v=y.raw.data()+size_t(r)*step;
                                uint32x4_t s=vdupq_n_u32(0),t=s;
                                for(int j=0;j<front;j+=32){s=step16(u+j,v+j,s);t=step16(u+j+16,v+j+16,t);}
                                if(vaddvq_u32(vaddq_u32(s,t))>cr)continue;
                                ++lane.used;
                                if(q.valid[iq]&&y.valid[r]){
                                    u=packed?q.raw.data()+size_t(cap)*front+size_t(iq)*(d-front):u+front;
                                    v=packed?y.raw.data()+size_t(cap)*front+size_t(r)*(d-front):v+front;
                                    bool discard=false;
                                    for(int h=0;h<d-front;h+=64){
                                        for(int z=h;z<min(h+64,d-front);z+=32){s=step16(u+z,v+z,s);t=step16(u+z+16,v+z+16,t);}
                                        if(vaddvq_u32(vaddq_u32(s,t))>cr){discard=true;break;}
                                    }
                                    if(discard)continue;
                                }
                            }else if(!sq&&(!mixed||(q.valid[iq]&&y.valid[r]))){
                                ++lane.used;
                                if(reject(q.pr.data()+size_t(iq)*k,y.pr.data()+size_t(r)*k,k,cp,chunk))continue;
                            }else if(reject(q.raw.data()+size_t(iq)*d,y.raw.data()+size_t(r)*d,d,cr,64))continue;
                        }
                        ++lane.low;
                        if(raw_reject(x,y.row(r),d,fp_limit))continue;
                        ++lane.fp;
                        if(verify(x,y.row(r),d,theta))lane.hits.push_back((U(1+(a?j+l:i))<<32)+1000000000ULL+(a?i:j+l));
                    }
                    j+=len;
                }
            };
            // Left owns same-epoch pairs. In owner mode one absolute state tile stays on a worker.
            int stop[2]={end[1],start[0]};
            if(grid||stripe){
                // Pick the rectangle separately for each direction from actual batch and live counts.
                // A thin opposite state needs query parallelism. A thin delta needs state parallelism.
                for(int a:{0,1}){
                    const int left=head[1-a],width=stop[a]-left;
                    if(!width||!m[a])continue;
                    int groups=1;
                    while(grid&&2*groups<=m[a]&&p%(2*groups)==0&&width<32*(p/groups))groups*=2;
                    int lanes=p/groups,group=tid/lanes,col=tid%lanes;
                    int q0=start[a]+int(int64_t(m[a])*group/groups),q1=start[a]+int(int64_t(m[a])*(group+1)/groups);
                    int j0=left+int(int64_t(width)*col/lanes),j1=left+int(int64_t(width)*(col+1)/lanes);
                    for(int from=j0;from<j1;from+=tile)
                        for(int i=q0;i<q1;i++)scan(a,i,from,min(j1,from+tile));
                }
                #pragma omp barrier
            }else if(query){
                #pragma omp for schedule(static)
                for(int u=0;u<m[0]+m[1];u++){
                    int a=u>=m[0];scan(a,start[a]+u-a*m[0],head[1-a],stop[a]);
                }
            }else{
                for(int a:{0,1}){
                    if(!m[a])continue;
                    int first=head[1-a]/tile,last=(stop[a]+tile-1)/tile;
                    int pad=dynamic?0:(first%p);
                    #pragma omp for schedule(runtime) nowait
                    for(int b=first-pad;b<last;b++){
                        if(b<first)continue;
                        for(int i=start[a];i<end[a];i++)scan(a,i,max(head[1-a],tile*b),min(stop[a],tile*(b+1)));
                    }
                }
                #pragma omp barrier
            }
            #pragma omp master
            {
                U done=ns();for(int r=start[0]+start[1];r<end[0]+end[1];r++)latency.push_back(done-(rate?begin+U(r)*1000000000ULL/rate:t0));
            }
        }
    }
    U elapsed=ns()-begin;vector<U> hits;U cells=0,low=0,fp=0,encoded=0,used=0,mx=0;
    for(auto& l:lanes){hits.insert(hits.end(),l.hits.begin(),l.hits.end());cells+=l.cells;low+=l.low;fp+=l.fp;used+=l.used;encoded+=l.encoded;mx=max(mx,l.cells);}
    sort(hits.begin(),hits.end());sort(latency.begin(),latency.end());
    require(adjacent_find(hits.begin(),hits.end())==hits.end(),"duplicate");
    ofstream f(av[2],ios::binary);f.write((char*)hits.data(),8*hits.size());f.close();require(f.good(),"output");
    cout<<latency.size()<<' '<<elapsed<<' '<<latency[latency.size()*99/100]<<' '<<hits.size()<<' '<<cells<<' '<<low<<' '<<fp<<' '<<encoded<<' '<<used<<' '<<mx<<' '<<cap<<endl;
}
