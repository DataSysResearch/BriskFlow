"""Randomized, matched inputs. Optional native delta control uses its original harness."""
from full import *
if 'DELTA_SRC' in os.environ:
    sys.path.insert(0,os.environ['DELTA_SRC'])
    import run as native
    native.work=out/'native';native.work.mkdir(exist_ok=True)
    for src in [*root.glob('*.bin'),*root.glob('*.basis'),Path(os.environ['DELTA_BIN'])]:
        dst=native.work/('replay' if str(src)==os.environ['DELTA_BIN'] else src.name)
        if not dst.exists():dst.symlink_to(src.resolve())
    os.environ['DELTA_PIN']='1'
rng=random.Random(298)
with (res/'confirm.csv').open('x',newline='') as f:
    wr=csv.writer(f,lineterminator='\n');wr.writerow('case P rep mode K_s hits digest'.split())
    for rep in range(3):
        jobs=[(name,p) for p in (16,32) for name in ranks];rng.shuffle(jobs)
        for name,p in jobs:
            modes=['ref','fixed','auto']+(['shared'] if 'DELTA_SRC' in os.environ else [])
            rng.shuffle(modes)
            for mode in modes:
                if mode=='shared':
                    _,v=native.run(name,'shared',32,p);speed=v[0]/1000;hits=v[3];sha=v[5];assert hits==v[4]
                else:
                    c={'ref':cfg(name,p=p,impl='ref',sync='bar'),
                       'fixed':cfg(name,ranks[name],1,p=p,impl='slab'),
                       'auto':cfg(name,min(256,cases[name][3]),2,'feedback',p=p,impl='slab')}[mode]
                    r=run(c,rep);speed=r[-2];hits=r[18];sha=r[-1]
                assert sha==expected[name]
                wr.writerow([name,p,rep,mode,speed,hits,sha]);f.flush()
                print(name,p,rep,mode,speed,flush=True)
