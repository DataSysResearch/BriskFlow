from full import *
import bench
bench.root=out/'beyond'
configs=[]
for name in ('cohere768','openai1536'):
    n=cases[name][0]-6800;r=ranks[name]
    for s,f in [(1,0),(100,0),(100,1),(100,2)]:
        for k,t,sch in [(0,1,'stripe'),(r,1,'stripe'),(256,5,'feedback'),(256,6,'feedback'),(256,7,'feedback')]:
            configs.append(cfg(name,k,t,sch,n=n,w=6000,j=20,s=s,f=f,impl='elastic'))
os.environ['POLICY']=str(out/'policy')
suite('promotion',configs,3)
