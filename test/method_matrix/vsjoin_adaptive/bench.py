import csv, hashlib, os, random, subprocess, sys
from pathlib import Path
from collections import defaultdict
from statistics import median

out=Path(os.environ['OUT'])
root=Path(os.environ['DELTA_TMP'])
res=Path(os.environ.get('RES','results'))
cases={'sift50k':(49232,12000,.9548,128),'nvd384':(3732,2000,.9566,384),
       'cohere768':(19232,6000,.9448,768),'openai1536':(18232,6000,.9541,1536)}
with open('expected.csv') as f: expected=dict(csv.reader(f))
columns='case n W stride jitter flip theta P B impl rank tail sched sync rep inputs ns epoch99_ns hits pairs keep slow full wait_ns writes cap K_s digest'.split()
def run(cfg,rep=0,env=None):
    name,n,w,s,j,flip,th,p,b,impl,k,t,sch,sync=cfg
    dest=out/'pairs'
    if impl=='ref':
        cmd=[out/'reference',root/name,dest,n,0,'sq',p,b,w,s,j,th,sch,0,flip,0]
    else:cmd=[out/impl,root/name,dest,n,p,b,w,s,j,th,flip,k,t,sch,sync]
    x=subprocess.run(list(map(str,cmd)),capture_output=True,env=env,timeout=180)
    if x.returncode:raise RuntimeError((cmd,x.returncode,x.stderr[-500:]))
    q=list(map(int,x.stdout.split()));assert len(q)==11
    if impl=='ref':q=q[:5]+['',q[5],q[6],'','',q[10]]
    raw=dest.read_bytes();assert len(raw)==q[3]*8
    digest=hashlib.sha256(raw).hexdigest()
    if name in expected and (n,w,s,j,th)==(*cases[name][:2],1,0,cases[name][2]):assert digest==expected[name],(name,digest)
    return [*cfg,rep,*q,round(q[0]*1e6/q[1],4),digest]

def cfg(name,k=0,t=1,sch='stripe',sync='pipe',p=16,b=32,n=None,w=None,s=1,j=0,f=0,impl='window',theta=None):
    count,W,th,d=cases[name]
    return (name,min(n or count,count),W if w is None else w,s,j,f,theta or th,p,b,impl,k,t,sch,sync)

def suite(tag,configs,reps):
    seen={};rnd=random.Random(42);res.mkdir(parents=True,exist_ok=True)
    with (res/(tag+'.csv')).open('x',newline='') as f:
        wr=csv.writer(f,lineterminator='\n');wr.writerow(columns)
        for rep in range(reps):
            rnd.shuffle(configs)
            for c in configs:
                r=run(c,rep);key=c[:7];hit=(r[18],r[19],r[-1]);assert seen.setdefault(key,hit)==hit,(c,hit,seen[key])
                wr.writerow(r);f.flush();print(*c[:2],*c[7:],rep,r[-2],flush=True)

if __name__=='__main__':
    suite('screen',[cfg(name,k,t,n=6800) for name,(_,_,_,d) in cases.items() for k in [0,32,64,96,128,160,192,224,256] if k<=d for t in (0,1) if k or t]+[cfg(name,n=6800,impl='ref',sync='bar') for name in cases],2)
