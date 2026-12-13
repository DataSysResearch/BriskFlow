from bench import *
import numpy as np
import math,bench
folder=out/'tiny';folder.mkdir(exist_ok=True);bench.root=folder
rng=np.random.default_rng(99);count=0
def score64(i,j):
    # Explicit scalar order. Python 3.12 sum() uses compensated summation.
    s=0.0
    for u,v in zip(i,j):
        z=float(u)-float(v);s+=z*z
    return math.exp(-.1*math.sqrt(s))
impl=sys.argv[1] if len(sys.argv)>1 else 'window'
for d in (128,768):
    n=139
    left,right=[rng.normal(size=(n,d)) for _ in range(2)]
    right[::3]=left[::3];left[1::4]=left[0];right[1::4]=left[0]
    a,b=[(x/np.linalg.norm(x,axis=1,keepdims=True)).astype('<f4') for x in (left,right)]
    for side,x in (('left',a),('right',b)):
        with (folder/f'oracle_{side}.bin').open('wb') as f:
            np.array([n,d],'<u4').tofile(f);x.tofile(f)
    np.linalg.qr(rng.normal(size=(d,128)))[0].T.copy().tofile(folder/'oracle.basis')
    cases['oracle']=(n,13,.95,d)
    score=np.array([[score64(i,j) for j in b] for i in a])
    for w,s,j,f in [(0,1,0,0),(1,3,6,1),(7,10,2,0),(30,1,10,0),(150,1,1,0)]:
        for theta in (1.,.86,float(score[0,2])):
            for p,bs,sync,sch in [(1,1,'bar','stripe'),(3,4,'pipe','cyclic'),(8,7,'pipe','queue'),(4,32,'pipe','stripe'),(8,1,'pipe','stripe')]:
                for k,t in ([(0,1),(32,1),(64,0),(128,1)] if impl=='window' else ([(128,2),(32,1),(128,0)] if impl!='elastic' else [(128,5),(32,3),(32,4),(64,1),(128,6),(128,7)])):
                    c=cfg('oracle',k,t,'feedback' if impl!='window' and bs in (1,32) else sch,sync,impl=impl,p=p,b=bs,w=w,s=s,j=j,f=f,theta=theta)
                    r=run(c,env=dict(os.environ,TRACE=str(out/'ticks'),STALL='1'))
                    z=np.loadtxt(out/'ticks',dtype=int);l=z[z[:,0]==0];rr=z[z[:,0]==1]
                    assert len(l)==n and np.array_equal(rr[:,2],[i for i in range(n) if i%s==0 or (f and i>=n//2)])
                    assert np.all(abs(z[:,2]-z[:,3])<=j)
                    eligible=abs(l[:,3,None]-rr[:,3])<=w
                    u,v=np.where(eligible & (score[:,:len(rr)]>=theta))
                    gold=((u+1)<<32)+v+1000000000
                    assert eligible.sum()==r[19] and np.array_equal(gold,np.fromfile(out/'pairs','<u8')),(c,len(gold),r)
                    count+=1
print('PASS',count,'FP64 pair sets and eligible counts including threshold ties')
