from full import *
import numpy as np

# With positive probes results must be a subset of ground truth, with no duplicates.
def run_matrix(tag,work,reps):
    rnd=random.Random(123);truth={}
    with (res/(tag+'.csv')).open('x') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow('case n W theta P B stride jitter flip method lag K probe rep ns epoch99_ns hits visited kept full K_s recall sha256'.split())
        for rep in range(reps):
            rnd.shuffle(work)
            for name,n,w,th,p,s,j,flip,modes in work:
                key=(name,n,w,th,p,s,j,flip);k=ranks[name];b=32
                args=[out/'index',root/name,out/'pairs',n,p,b,w,s,j,th,flip,k]
                def slab(auto):
                    r=run(cfg(name,min(cases[name][3],256) if auto else k,2 if auto else 1,
                              'feedback' if auto else 'stripe',p=p,b=b,n=n,w=w,s=s,j=j,f=flip,theta=th,impl='slab'),rep)
                    return r[15:26]
                if key not in truth:
                    slab(False);truth[key]=np.fromfile(out/'pairs','<u8')
                gold=truth[key];choices=modes.copy();rnd.shuffle(choices)
                for mode,lag,K,pr in choices:
                    if mode in ('slab','auto'):q=slab(mode=='auto')
                    elif mode.startswith('pack'):
                        env=dict(os.environ,PACK_AGE=str(lag),PACK_MODE=mode[4])
                        for tag_,flag in [('eager','EAGER'),('cyc','CYCLIC'),('row','ROW')]:
                            if tag_ in mode:env['PACK_'+flag]='1'
                        if 'left' in mode:env['PACK_ONLY']='0'
                        if 'right' in mode:env['PACK_ONLY']='1'
                        q=run(cfg(name,k,p=p,b=b,n=n,w=w,s=s,j=j,f=flip,theta=th,impl='pack'),rep,env)[15:26]
                    else:
                        args[0]=out/('striped' if mode=='striped' else 'index')
                        q=list(map(int,subprocess.check_output([str(x) for x in args+[lag,K,pr]],timeout=150).split()))
                    a=np.fromfile(out/'pairs','<u8');assert q[3]==len(a) and np.all(a[1:]>a[:-1])
                    if pr<=0:assert np.array_equal(gold,a),(key,mode,len(gold),len(a))
                    else:assert np.isin(a,gold,assume_unique=True).all()
                    wr.writerow([name,n,w,th,p,b,s,j,flip,mode,lag,K,pr,rep,*q[1:6],q[7],round(1e6*q[0]/q[1],3),
                                 len(a)/len(gold) if len(gold) else '',hashlib.sha256(a).hexdigest()]);f.flush()
                print(rep,name,w,th,p,flush=True)

base=[('slab',0,0,0),('auto',0,0,0),('local',0,0,0)]
main=base+[('all',0,16,-2),('ball',0,16,0),('tier',256,16,0),('shell',0,16,-1),('ball64',0,64,0),('shell64',256,64,-1),
           ('ivf1',0,16,1),('ivf4',0,16,4),('ivf8',0,16,8),('ivf64_8',0,64,8),('tier4',256,16,4)]
if __name__=='__main__':
    run_matrix('main',[(name,n,w,th,16,1,0,0,main) for name,(n,w,th,d) in cases.items()],3)
