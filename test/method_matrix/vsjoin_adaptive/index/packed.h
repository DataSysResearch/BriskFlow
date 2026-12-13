// One immutable Global tile per 16 consecutive arrival IDs. The four-byte
// groups of 16 records are adjacent, so each UDOT accumulates four distances.
struct Packed {
    int k,lag,mode;
    Bytes z;
    vector<unsigned> sums;
    Packed(int cap,int rank,int age,int method):k(rank),lag(age),mode(method),
        z(size_t(cap)*rank),sums(cap){}
    int boundary(int published)const{return max(0,published-lag)/16*16;}
    // Input is already published. Ownership is by tile, never by byte.
    void publish(const Ring& src,int prev,int last,int head,int cap,int id,int p){
        int first=max(boundary(prev),head/16*16);
        for(int i=first+id*16;i<boundary(last);i+=p*16){
            int r=i%cap;
            for(int t=0;t<16;t++){
                auto* x=src.pr.data()+(r+t)*k;uint32x4_t sum={};
                for(int h=0;h<k;h+=16){
                    auto v=vld1q_u8(x+h);sum=vdotq_u32(sum,v,v);
                    for(int l=0;l<16;l+=4)memcpy(z.data()+r*k+(h+l)*16+t*4,x+h+l,4);
                }
                sums[r+t]=vaddvq_u32(sum);
            }
        }
    }
    template<int R,bool Dot>
    inline unsigned filter(const uint8_t* u,int row,unsigned qu,unsigned lim)const{
        uint32x4_t s[4]={};const uint8_t* data=z.data()+row*R;
        for(int h=0;h<R;h+=4){
            uint32_t v;memcpy(&v,u+h,4);
            auto q=vreinterpretq_u8_u32(vdupq_n_u32(v));
            for(int t=0;t<4;++t){
                auto x=vld1q_u8(data+16*t);
                if constexpr(Dot)s[t]=vdotq_u32(s[t],x,q);
                else {
                    auto diff=vqsubq_u8(vabdq_u8(x,q),vdupq_n_u8(1));
                    s[t]=vdotq_u32(s[t],diff,diff);
                }
            }
            data+=64;
        }
        // ||floor(clip(Pq))-floor(clip(Px))|| <= 256 * ||P(q-x)|| + sqrt(R).
        const uint32_t weights[4]={1,2,4,8};uint32x4_t bits={};
        auto w=vld1q_u32(weights);
        for(int t=0;t<4;t++){
            auto d=s[t];
            if constexpr(Dot)d=vsubq_u32(vaddq_u32(vdupq_n_u32(qu),vld1q_u32(sums.data()+row+4*t)),vshlq_n_u32(d,1));
            bits=vorrq_u32(bits,vandq_u32(w,vcleq_u32(d,vdupq_n_u32(lim))));w=vshlq_n_u32(w,4);
        }
        return vaddvq_u32(bits);
    }
};
