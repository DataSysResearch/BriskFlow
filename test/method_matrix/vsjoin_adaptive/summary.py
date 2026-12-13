from bench import *
for filename in sys.argv[1:]:
    rows=list(csv.DictReader(open(filename)));groups=defaultdict(lambda:defaultdict(list))
    keys=sys.argv[0]
    for r in rows:
        key=' '.join(r[i] for i in os.getenv('KEY','case').split())
        tag='/'.join(r[i] for i in os.getenv('TAG','rank tail').split()) if r['impl']!='ref' else 'ref'+r['sched']
        groups[key][tag].append(float(r[os.getenv('VALUE','K_s')]))
    for key,g in sorted(groups.items()):
        print(key,' '.join('%s=%.2f'%(tag,median(v)) for tag,v in sorted(g.items(),key=lambda x:-median(x[1]))[:int(os.getenv('LIMIT','20'))]))
