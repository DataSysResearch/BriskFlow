from bench import *
import bench,numpy as np
folder=out/'wrap';folder.mkdir(exist_ok=True);bench.root=folder
n=9100;d=128;W=400;J=15;step=100
rng=np.random.default_rng(915)
cases['wrap']=(n,W,.955,d)
ids=rng.integers(0,d,size=(2,n))
for side,idx in zip(('left','right'),ids):
    with (folder/f'wrap_{side}.bin').open('wb') as f:
        np.array([n,d],'<u4').tofile(f);np.eye(d,dtype='<f4')[idx].tofile(f)
np.eye(d,dtype='<f8').tofile(folder/'wrap.basis')
count=0
for p,b in [(3,7),(8,32),(16,16)]:
    for sync in ('pipe','bar'):
        for t in (5,6,7):
            c=cfg('wrap',128,t,'feedback',sync,p=p,b=b,j=J,s=step,f=2,impl='elastic')
            path=out/'wraptrace';policy=out/'policy'
            r=run(c,env=dict(os.environ,TRACE=str(path),POLICY=str(policy),STALL='1'))
            if count==0:
                trace=np.loadtxt(path,dtype=int);l=trace[trace[:,0]==0];rr=trace[trace[:,0]==1]
                assert np.array_equal(rr[:,2],[i for i in range(n) if (i//2048)%2 or i%step==0])
                assert len(l)==n and np.all(abs(trace[:,2]-trace[:,3])<=J)
                # Orthogonal one-hot vectors can only match the same label.
                gold=[];eligible=0
                for i in range(0,n,64):
                    ok=abs(l[i:i+64,3,None]-rr[:,3])<=W;eligible+=int(ok.sum())
                    a,v=np.where(ok & (ids[0,i:i+64,None]==ids[1,:len(rr)]))
                    gold.extend(((a+1+i)<<32)+v+1000000000)
            assert r[19]==eligible and np.array_equal(gold,np.fromfile(out/'pairs','<u8'))
            active=np.loadtxt(policy,dtype=int)[:,1]>0
            assert np.count_nonzero(active[1:]!=active[:-1])>=3
            count+=1
print('PASS',count,'forced-stall recurrent phase transitions with independent pair IDs',len(gold),'eligible',eligible)
