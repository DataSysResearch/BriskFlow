from full import *
configs=[]
for name,r in ranks.items():
    for k,t,sch in [(r,1,'stripe'),(r,1,'feedback'),(r,1,'queue'),(min(256,cases[name][3]),2,'feedback')]:
        configs.append(cfg(name,k,t,sch,impl='slab'))
os.environ['POLICY']=str(out/'policy')
suite('slab',configs,3)
