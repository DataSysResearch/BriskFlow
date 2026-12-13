from full import *
import bench
os.environ['POLICY']=str(out/'policy')
configs=[]
# Same ordered rows as beyond.py. Repeated alternations begin with a thin right stream.
bench.root=out/'beyond'
for name in ('cohere768','openai1536','sift50k'):
    n=min(cases[name][0]-6800,14000);d=cases[name][3];r=ranks[name]
    for s,flip in [(1,0),(100,0),(100,1),(100,2)]:
        for k,t,sch in [(0,1,'stripe'),(r,1,'stripe'),(min(d,256),5,'feedback')]:
            configs.append(cfg(name,k,t,sch,n=n,w=6000,j=20,s=s,f=flip,impl='elastic'))
suite('phase',configs,3)
bench.root=root
suite('lazy',[cfg(name,ranks[name],t,n=5000,w=1000,impl='elastic',theta=theta) for name in ('sift50k','openai1536','cohere768') for t in (0,1,3,4) for theta in (None,.985)],3)
