from full import *
import bench, numpy as np
# Exclude all 6800 screening rows. NVD has no remaining suffix.
folder=out/'beyond';folder.mkdir(exist_ok=True)
configs=[]
for name in ('cohere768','openai1536','sift50k'):
    n=min(cases[name][0]-6800,14000);d=cases[name][3];r=ranks[name]
    for side in ('left','right'):
        f=root/f'{name}_{side}.bin';a=np.memmap(f,'<f4','r',offset=8+6800*4*d,shape=(n,d))
        with (folder/f.name).open('wb') as h:
            np.array([n,d],'<u4').tofile(h);a.tofile(h)
    b=root/(name+'.basis');target=folder/b.name
    if not target.exists():target.symlink_to(b.resolve())
    for s,flip in [(1,0),(100,0),(100,1)]:
        for impl,k,t,sch,sync in [('ref',0,1,'stripe','bar'),('slab',0,1,'stripe','pipe'),('slab',r,1,'stripe','pipe'),('slab',r,1,'queue','pipe'),('slab',min(d,256),2,'feedback','pipe')]:
            configs.append(cfg(name,k,t,sch,sync,n=n,w=6000,j=20,s=s,f=flip,impl=impl))
bench.root=folder
suite('beyond',configs,3)
