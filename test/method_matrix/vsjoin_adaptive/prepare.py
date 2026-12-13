"""Build an orthonormal training basis and disjoint test rows, never overwrite source files."""
from bench import cases,root
from pathlib import Path
import numpy as np
import sys,time
src=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=True)
for name,(count,_,_,dim) in cases.items():
    train=[]
    for side in ('left','right'):
        f=src/f'{name}_{side}.bin';n,d=map(int,np.fromfile(f,'<u4',2))
        assert n==count+768 and d==dim
        a=np.memmap(f,'<f4','r',offset=8,shape=(n,d));train.append(a[:512])
        with (root/f.name).open('xb') as out:
            np.array([count,d],'<u4').tofile(out);a[768:].tofile(out)
    start=time.monotonic();x=np.vstack(train).astype(float);x-=x.mean(0)
    u=np.random.default_rng(7).normal(size=(d,min(256,d)))
    for _ in range(3):u=np.linalg.qr(x.T@(x@u))[0]
    z=x@u;u=u@np.linalg.eigh(z.T@z)[1][:,::-1]
    with (root/f'{name}.basis').open('xb') as f:u.T.copy().tofile(f)
    print(name,'fit_seconds',time.monotonic()-start)
