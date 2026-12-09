"""Audit the original native methods; do not use PersistentVectorJoinRuntime."""
from __future__ import annotations
import argparse,hashlib,json,os,resource,statistics,struct,subprocess,time,random
from pathlib import Path
import numpy as np

METHODS=['shared_bf','shared_ivf','cluster_bf','cluster_ivf','vsjoin']
PS=[1,2,4,8,16]

def run(args):
 root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
 exe=Path(args.executable)
 env=dict(os.environ,SAGEFLOW_LOG_LEVEL='error',SAGEFLOW_EVICTION_MULTIPLIER='1.5',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 data={name:np.load(root/(name+'.npy')) for name in ['control128','real96','real600']}
 truth_cache={}
 def oracle(dataset,threshold,window):
  key=(dataset,threshold,window)
  if key not in truth_cache:
   v=data[dataset].astype('float64');norm=(v*v).sum(1);d=np.maximum(0,norm[:,None]+norm[None,:]-2*v@v.T)
   ts=np.arange(len(v))*10;mask=(d<=(-np.log(threshold)/.1)**2+1e-12)&(abs(ts[:,None]-ts[None,:])<=window)
   a,b=np.nonzero(mask);truth_cache[key]={(int(i+1),int(1000000000+j)) for i,j in zip(a,b)}
  return truth_cache[key]
 schedule=[]
 # Same corpus for every strategy. VSJoin rows are diagnostics, never ranked.
 for dataset,window in [('control128',10000),('real96',5120)]:
  for method in METHODS:
   for p in PS:
    repeats=1 if method=='vsjoin' else 3
    for repeat in range(repeats):schedule.append((dataset,method,p,.95,window,2,0,1,0,repeat,'core'))
 # Larger real subset, baseline/index maintenance plus finite-window expiration.
 for method in METHODS[:-1]:
  for p in PS:
   for repeat in range(3):schedule.append(('real600',method,p,.95,5120,2,0,1,0,repeat,'real_scale'))
 for method in METHODS[:-1]:
  for p in [4,16]:schedule.append(('real600',method,p,.95,640,2,0,1,0,0,'expiry'))
 # Cold start, multicast range, threshold, background rebuild and added-metric controls.
 for method in ['cluster_bf','cluster_ivf','vsjoin']:
  schedule.append(('real96',method,4,.95,5120,2,1,1,0,0,'cold'))
 for method in ['cluster_bf','cluster_ivf']:
  for k in [1,4]:schedule.append(('real96',method,4,.95,5120,k,0,1,0,0,'multicast'))
 for threshold in [.9,.99]:schedule.append(('control128','vsjoin',1,threshold,10000,2,0,1,0,0,'threshold'))
 schedule.append(('real96','vsjoin',1,.95,5120,2,0,2,1200,0,'rebuild'))
 for method in METHODS:
  for level in [0,2]:schedule.append(('real96',method,4,.95,5120,2,0,level,0,0,'metric_control'))
 for method in ['shared_hnsw','cluster_hnsw']:schedule.append(('real96',method,1,.95,5120,2,0,1,0,0,'hnsw_stub'))
 manifest={'scope':'Original JoinOperator + original JoinMethod/WindowState/ConcurrencyManager/Index. Native preferred upstream partitioners; owned FIFO worker queues and synchronous result collector in the test harness. Not the full Stream graph.',
 'executable_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),
 'library_sha256':hashlib.sha256(Path('/root/icpp-demo/sageFlow/build/lib/libsageflow.so').read_bytes()).hexdigest(),
 'cpu_affinity':sorted(os.sched_getaffinity(0)),'cpu_quota':Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
 'dataset_shapes':{k:list(v.shape) for k,v in data.items()},'dataset_sha256':{k:hashlib.sha256((root/(k+'.bin')).read_bytes()).hexdigest() for k in data},'threshold_metric':'exp(-.1*L2)',
 'uid_contract':'left UID=i+1; right UID=1e9+i; stream-qualified mirrored real vectors; same entity across streams is included in truth',
 'router_training':'warm: each native preferred router is trained on this dataset before timing; cold: as-shipped online collection. Both sides own a native router.',
 'timing':'init, feed/route/queues/apply/synchronous sink makespan, close are separate; queue idle and full Stream scheduler/source/sink queues are not attributed',
 'metric_levels':'0=new breakdown disabled; 1=coarse; 2=coarse+distance timers. Existing SAGEFLOW_ENABLE_METRICS stays ON for all cases.',
 'distance_timer':'level2 distance_all includes calls in routing, query, and rebuilding; inclusive/nested; thread-local accumulation then batched publication',
 'schedule_seed':42,'matrix_cases':len(schedule),'repetitions':'3 on core baselines and real_scale; one diagnostic on unsafe VSJoin and stress cases; no warmup; audit not a publication performance study'}
 (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
 random.Random(42).shuffle(schedule)
 rows=[]
 def no_core():resource.setrlimit(resource.RLIMIT_CORE,(0,0))
 with (root/'matrix.jsonl').open('w') as log:
  for number,case in enumerate(schedule):
   dataset,method,p,threshold,window,k,cold,level,pause,repeat,group=case
   name=f'{number:03d}-{group}-{dataset}-{method}-p{p}'
   out=root/'runs'/(name+'.json');out.parent.mkdir(exist_ok=True)
   cmd=[str(exe),str(root/(dataset+'.bin')),str(out),method,str(p),str(threshold),str(window),str(k),str(cold),str(level),str(pause)]
   row=dict(case=name,group=group,dataset=dataset,method=method,p=p,threshold=threshold,window=window,multicast_k=k,cold=bool(cold),metric_level=level,repeat=repeat)
   started=time.monotonic()
   try:
    result=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=25,preexec_fn=no_core)
    (root/'runs'/(name+'.log')).write_text(result.stdout+'\nSTDERR\n'+result.stderr)
    row['returncode']=result.returncode
    if result.returncode==0 and out.exists():
     payload=json.loads(out.read_text());row.update(payload)
     values=np.fromfile(str(out)+'.pairs',dtype='<u8');assert len(values)%2==0
     actual=set(map(tuple,values.reshape(-1,2).tolist()));expected=oracle(dataset,threshold,window)
     row.update(tp=len(actual&expected),fp=len(actual-expected),fn=len(expected-actual),expected_pairs=len(expected),recall=len(actual&expected)/len(expected),precision=len(actual&expected)/len(actual) if actual else None,duplicate_pairs=payload['raw_pairs']-len(actual))
     row['completion_valid']=row['completed_tasks']==row['enqueued_tasks']
     row['metric_counts_valid']=level==0 or row['breakdown']['apply']['calls']==row['completed_tasks']==row['legacy']['apply_processing_count']
     row['topology_valid']=method not in ['cluster_ivf','cluster_hnsw','vsjoin']
     row['performance_valid']=row['completion_valid'] and row['metric_counts_valid'] and row['topology_valid'] and row['fp']==0 and (method!='shared_bf' or row['fn']==0) and method not in ['shared_hnsw','cluster_hnsw']
     row['status']='measured_valid_scope' if row['performance_valid'] else 'diagnostic_only'
     row['routed_amplification']=row['enqueued_tasks']/row['input_records']
     row['index_insert_amplification']=(row['legacy']['total_records_left']+row['legacy']['total_records_right'])/row['input_records']
    else:row.update(status='crashed_or_error',performance_valid=False,error=(result.stderr+result.stdout)[-2000:])
   except subprocess.TimeoutExpired:
    row.update(status='timeout',performance_valid=False,error='25 second per-case budget; no fabricated completion or timings')
   except Exception as e:row.update(status='runner_error',performance_valid=False,error=repr(e))
   row['subprocess_wall_seconds']=time.monotonic()-started
   rows.append(row);log.write(json.dumps(row)+'\n');log.flush()
   print(json.dumps({key:row.get(key) for key in ['case','status','recall','precision','raw_pairs','unique_pairs','execution_ns']}),flush=True)
 (root/'matrix.json').write_text(json.dumps(rows,indent=2))
 # Unsupported configurable-index cells are represented explicitly, not rerun under aliases.
 blocked=[]
 for p in PS:
  for local,global_type in [('ivf','ivf'),('bf','bf'),('ivf','bf'),('bf','hnsw'),('hnsw','ivf')]:
   blocked.append(dict(method='vsjoin',p=p,requested_local=local,requested_global=global_type,status='blocked_config_ignored',actual_local='bf',actual_global='ivf',time_ns=None,recall=None,evidence='JoinStrategyFactory hard-codes Local=BruteForce/Global=IVF; global builder also hard-codes IVF'))
 (root/'blocked-index-matrix.json').write_text(json.dumps(blocked,indent=2))
 print('completed',len(rows),'diagnostic and benchmark cases; blocked index variants',len(blocked))

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--executable',default='/tmp/briskflow-native-method-replay');run(parser.parse_args())
