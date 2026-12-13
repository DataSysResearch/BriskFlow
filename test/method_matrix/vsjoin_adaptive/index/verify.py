"""Independent serial FP64 pair enumeration. Slab exports only arrival/event times."""
from bench import *
import numpy as np,math
folder=out/'test_index';folder.mkdir(exist_ok=True)
rng=np.random.default_rng(99);n=173;count=0

def score(i,j):
    s=0.
    for u,v in zip(i,j):
        z=float(u)-float(v);s+=z*z
    return math.exp(-.1*math.sqrt(s))

for d in (128,768):
    a,b=rng.normal(size=(2,n,d));b[::3]=a[::3];a[1::4]=a[0];b[1::4]=a[0]
    a,b=[(x/np.linalg.norm(x,axis=1,keepdims=True)).astype('<f4') for x in (a,b)]
    for side,x in [('left',a),('right',b)]:
        with open(folder/f'case_{side}.bin','wb') as f:
            np.array([n,d],'<u4').tofile(f);x.tofile(f)
    a[:16].tofile(folder/'case.c16')
    np.linalg.qr(rng.normal(size=(d,128)))[0].T.copy().tofile(folder/'case.basis')
    scores=np.array([[score(x,y) for y in b] for x in a])
    for w,s,j,flip in [(0,1,0,0),(1,3,6,1),(7,10,2,0),(30,1,10,0),(180,1,1,0)]:
        for p,B in [(1,1),(3,7),(8,32)]:
            for theta in (1.,.86,float(scores[0,2])):
                args=[folder/'case',folder/'out',n,p,B,w,s,j,theta,flip,128]
                def check(binary,extra,env):
                    subprocess.check_output(list(map(str,[out/binary,*args,*extra])),env=dict(os.environ,**env),timeout=10)
                    return np.fromfile(folder/'out','<u8')
                check('slab',[1,'stripe','pipe'],dict(TRACE=str(folder/'ticks')))
                z=np.loadtxt(folder/'ticks',dtype=int);l=z[z[:,0]==0];r=z[z[:,0]==1]
                i,h=np.where((abs(l[:,3,None]-r[:,3])<=w)&(scores[:,:len(r)]>=theta))
                expected=((i+1)<<32)+1000000000+h
                modes=[('striped',[0,0,0],{}),('index',[0,16,0],{}),('index',[17,16,-1],{})]
                modes += [('pack',[1,'stripe','pipe'],dict(STALL='1',**env)) for env in (
                    {},dict(PACK_CYCLIC='1'),dict(PACK_EAGER='1'),dict(PACK_ROW='1'),dict(PACK_AGE='21',PACK_MODE='0'),dict(PACK_MODE='2'))]
                for name,extra,env in modes:
                    x=check(name,extra,env)
                    assert np.array_equal(expected,x),(name,extra,env,args,len(expected),len(x))
                    count+=1
print('PASS',count,'independent FP64 output checks')
