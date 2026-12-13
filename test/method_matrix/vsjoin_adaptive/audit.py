"""Audit archived digests and eligibility, preserving the screening split in the trace key."""
import csv,sys
from collections import defaultdict
from pathlib import Path
from statistics import median
res=Path(sys.argv[1]);counts={};known={};eligible={};runs=0;groups=defaultdict(list)
with open('expected.csv') as f: expected=dict(csv.reader(f))
for f in sorted(res.glob('*.csv')):
    if f.stem=='medians':continue
    rows=list(csv.DictReader(f.open()));counts[f.stem]=len(rows)
    for r in rows:
        runs+=1
        if f.stem=='confirm':
            assert r['digest']==expected[r['case']]
            name=(f.stem,r['case'],r['P'],r['mode'])
        else:
            prefix=6800 if f.stem in ('beyond','phase','promotion') else 0
            key=(prefix,*(r[x] for x in 'case n W stride jitter flip theta'.split()))
            sig=(r['hits'],r['digest']);assert len(sig[1])==64 and known.setdefault(key,sig)==sig,(f,key)
            assert eligible.setdefault(key,r['pairs'])==r['pairs'],(f,key)
            name=(f.stem,*(r[x] for x in 'case n W stride jitter flip theta P B impl rank tail sched sync'.split()))
        groups[name].append(r)
with (res/'medians.csv').open('w',newline='') as f:
    wr=csv.writer(f,lineterminator='\n');wr.writerow('suite configuration repeats min_K median_K max_K epoch99_ms median_writes'.split())
    for key,rs in sorted(groups.items()):
        v=[float(r['K_s']) for r in rs]; assert len(set(r['rep'] for r in rs))==len(v)
        extra=[]
        for field,scale in [('epoch99_ns',1e-6),('writes',1)]:
            values=[float(r[field])*scale for r in rs if r.get(field)]
            extra.append(round(median(values),6) if values else '')
        wr.writerow([key[0],' '.join(key[1:]),len(v),min(v),median(v),max(v),*extra])
print(counts)
print('PASS',runs,'replays',len(groups),'groups',len(known),'trace keys plus confirm controls')
