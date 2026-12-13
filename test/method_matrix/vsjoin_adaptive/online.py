from full import *
configs=[]
for name,r in ranks.items():
    for k,t in [(r,1),(min(256,cases[name][3]),2)]:
        for sch in ['stripe','queue','feedback']:
            configs.append(cfg(name,k,t,sch,impl='adaptive'))
os.environ['POLICY']=str(out/'policy')
suite('online',configs,3)
