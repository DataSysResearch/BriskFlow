"""Faiss on both incremental streams, including Python glue in wall time."""
from geometry import *
from bench import expected,hashlib
import faiss,time
faiss.omp_set_num_threads(16)

def replay(name,n,w,th,d,p):
    L,R=[load(root/(name+'_'+s+'.bin'),d) for s in ('left','right')]
    centers=np.fromfile(root/(name+'.c16'),'<f4').reshape(-1,d)
    quant=[];db=[]
    for _ in range(2):
        q=faiss.IndexFlatL2(d);quant.append(q);idx=q
        if p:
            q.add(centers);idx=faiss.IndexIVFFlat(q,d,16,faiss.METRIC_L2);idx.nprobe=p
            assert idx.is_trained
        db.append(idx)
    hits=[];base=0;engine=0;probe=0;raw=0;B=32
    t0=time.perf_counter_ns()
    for lo in range(0,n,B):
        hi=min(n,lo+B);h=max(lo-w,0);ids=np.arange(lo,hi,dtype='int64')
        # Reclaim every 512 ticks. Check event time for every output.
        t=time.perf_counter_ns()
        if h-base>=512:
            for ix in db:
                assert ix.remove_ids(faiss.IDSelectorRange(base if p else 0,h if p else h-base))==h-base
            base=h
        if p:db[1].add_with_ids(R[lo:hi],ids)
        else:db[1].add(R[lo:hi])
        for side,x in enumerate((L,R)):
            ix=db[1-side]
            if ix.ntotal:
                z=time.perf_counter_ns()
                lim,_,y=ix.range_search(x[lo:hi],float((-10*np.log(th))**2+.001))
                probe+=time.perf_counter_ns()-z;engine+=time.perf_counter_ns()-t
                a=np.repeat(ids,np.diff(lim).astype('i8'));b=y+(0 if p else base)
                l,r=(b,a) if side else (a,b)
                mask=np.abs(l-r)<=w;l=l[mask];r=r[mask];raw+=len(l)
                diff=L[l].astype(float)-R[r].astype(float)
                take=np.exp(-.1*np.sqrt((diff*diff).sum(1)))>=th
                hits.append(((l[take]+1)<<32)+1000000000+r[take]);t=time.perf_counter_ns()
        if p:db[0].add_with_ids(L[lo:hi],ids)
        else:db[0].add(L[lo:hi])
        engine+=time.perf_counter_ns()-t
    elapsed=time.perf_counter_ns()-t0
    a=np.sort(np.concatenate(hits));assert (np.diff(a)>0).all()
    digest=hashlib.sha256(a.tobytes()).hexdigest()
    if p in (0,16):assert digest==expected[name],(name,digest,len(a))
    return [elapsed,engine,probe,raw,len(a),round(2*n*1e6/elapsed,3),round(2*n*1e6/engine,3),digest],a

with (res/'faiss.csv').open('x') as file:
    wr=csv.writer(file,lineterminator='\n');wr.writerow('version name impl nprobe ns engine_ns probe_ns candidates hits K_s engine_K_s digest recall'.split())
    for name in ('nvd384','sift50k','cohere768','openai1536'):
        for p in (0,4,8,16):
            row,a=replay(name,*cases[name],p)
            if not p:gold=a
            assert np.isin(a,gold,assume_unique=True).all()
            wr.writerow([faiss.__version__,name,'ivf' if p else 'flat',p,*row,len(a)/len(gold)]);file.flush();print(name,p,row[-3:-1],flush=True)
