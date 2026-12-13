from bench import *
import numpy as np,bench
# Synthetic cost skew. All inputs have the same clocks and eligible pair counts.
folder=out/'skew';folder.mkdir(exist_ok=True);bench.root=folder
rng=np.random.default_rng(776);d=384;n=6144
coords=np.arange(n)
left,right=[rng.normal(size=(n,d))*.46/np.sqrt(d) for _ in range(2)]
configs=[]
for name,near in [('spread',coords%8==0),('lump',coords%1024<128),('moving',(coords%1024<256)&((coords//1024)%2==1))]:
    cases[name]=(n,1024,.9448,d)
    for side,z in [('left',left),('right',right)]:
        x=z.copy();x[:,0]=1. if side=='left' else np.where(near,1.,-1.)
        x=(x/np.linalg.norm(x,axis=1,keepdims=True)).astype('<f4')
        with (folder/f'{name}_{side}.bin').open('wb') as f:
            np.array([n,d],'<u4').tofile(f);x.tofile(f)
    np.eye(d,dtype='<f8')[:128].tofile(folder/f'{name}.basis')
    for sch in ['queue','stripe','cyclic','feedback']+(['guided'] if len(sys.argv)>1 else []):
        configs.append(cfg(name,64,1,sch,b=16,impl='guided' if len(sys.argv)>1 else 'slab'))
suite('guided' if len(sys.argv)>1 else 'skew',configs,5)
