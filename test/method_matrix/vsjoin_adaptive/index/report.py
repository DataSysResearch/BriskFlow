"""Render medians from per-run logs. Run in the parent experiment directory."""
from bench import *
for filename in sys.argv[1:]:
    groups=defaultdict(lambda:defaultdict(list))
    for r in csv.DictReader(open(res/(filename+'.csv'))):
        groups[(r['case'],int(r['W']),r['theta'],int(r['P']),int(r['stride']),int(r['flip']))][r['method']].append(r)
    for key,rows in sorted(groups.items()):
        def med(m,col):return median(float(r[col]) for r in rows[m])
        print(*key,'hits',rows['slab'][0]['hits'] if 'slab' in rows else '-')
        print(' '.join('%s %.1f'%(m,med(m,'K_s')) for m in sorted(rows)))
        if 'all' in rows:
            print('skip vs all', ' '.join('%s %.3f'%(m,1-med(m,'visited')/med('all','visited')) for m in ('ball','tier','shell','shell64') if m in rows))
