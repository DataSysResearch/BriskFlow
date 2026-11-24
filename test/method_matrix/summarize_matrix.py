from pathlib import Path
from collections import defaultdict,Counter
import json,statistics,sys,math
ROOT=Path(sys.argv[1]);M=ROOT/'matrix';rows=json.loads((M/'matrix.json').read_text())
assert len(rows)==220
for r in rows:
 assert r['returncode']==0 and r['completion_valid'] and r['metric_counts_valid'],r['case']
 assert r['raw_pairs']>=r['unique_pairs'] and r['unique_pairs']==r['tp']+r['fp'] and r['expected_pairs']==r['tp']+r['fn']
 assert r['legacy']['total_emits']==r['raw_pairs']==r['breakdown']['join_function']['calls'] or r['metric_level']==0
 if r['metric_level']:
  b=r['breakdown'];assert b['apply']['calls']==r['completed_tasks']
  assert b['window_insert']['calls']==r['legacy']['total_records_left']+r['legacy']['total_records_right']
  assert b['candidate_fetch']['calls']==b['window_filter_and_copy']['calls']
  assert b['join_read_acquire']['calls']==b['join_read_hold']['calls']
  assert b['join_write_acquire']['calls']==b['join_write_hold']['calls']
  if r['method']=='vsjoin':assert b['local_query']['calls']==b['global_query']['calls']==b['uid_resolve']['calls']==b['candidate_fetch']['calls']
 r['family']='shared' if r['method'].startswith('shared_') else 'cluster_multicast' if r['method'].startswith('cluster_') else 'vsjoin'
 r['index_type']=r['method'].split('_',1)[1] if r['family']!='vsjoin' else None
 r['local_index_type']='bf' if r['family']=='vsjoin' else None
 r['global_index_type']='ivf' if r['family']=='vsjoin' else None
 r['intentional_pause_ms']=1200 if r['group']=='rebuild' else 0
 r['eligibility_reason']='as-shipped baseline; report quality alongside timing'
 r['requested_ivf_nlist']=16;r['requested_ivf_nprobes']=4
 r['effective_ivf_nlist']=max(32,int(4*math.sqrt(max(1,r['window']/10)))) if r['method']=='shared_ivf' else 16
 r['effective_ivf_nprobes']=max(3,r['effective_ivf_nlist']*30//100) if r['method']=='shared_ivf' else 4
 r['effective_config_provenance']='source audited: JoinOperator::initializeWithStrategyConfig; factory uses configured params for Cluster/VSJoin'
 r['requested_parameters_honored']=r['method']!='shared_ivf' or (r['requested_ivf_nlist']==r['effective_ivf_nlist'] and r['requested_ivf_nprobes']==r['effective_ivf_nprobes'])
 if r['method']=='shared_bf' and r['fn']:
  r['performance_valid']=False;r['status']='invalid_exact_recall';r['eligibility_reason']='exact BF missed ground-truth pairs in expiration stress'
 elif not r['requested_parameters_honored']:
  r['performance_valid']=False;r['status']='diagnostic_config_override';r['eligibility_reason']='explicit IVF nlist/nprobes were overridden; timings describe effective as-shipped configuration only'
 elif r['method']=='vsjoin':r['eligibility_reason']='threshold/ownership/local membership/global-resolution/rebuild defects; diagnostic only'
 elif r['method'] in ['cluster_ivf','cluster_hnsw']:r['eligibility_reason']='index branch uses one nonpartitioned shared pair, not per-partition indexes'
 elif r['method']=='shared_hnsw':r['eligibility_reason']='query_for_join stub returns no matches'
(M/'matrix-audited.json').write_text(json.dumps(rows,indent=2))
groups=defaultdict(list)
for r in rows:
 key=(r['group'],r['dataset'],r['method'],r['p'],r['threshold'],r['window'],r['multicast_k'],r['cold'],r['metric_level'])
 groups[key].append(r)
summary=[]
for key,xs in sorted(groups.items()):
 g,d,m,p,t,w,k,c,l=key
 b={s:None if not l or s=='distance_all' and l<2 else {'calls_mean':statistics.mean(x['breakdown'][s]['calls'] for x in xs),'total_ns_mean':statistics.mean(x['breakdown'][s]['total_ns'] for x in xs)} for s in xs[0]['breakdown']}
 summary.append(dict(group=g,dataset=d,method=m,p=p,threshold=t,window=w,multicast_k=k,cold=c,metric_level=l,repetitions=len(xs),execution_ms_median=statistics.median(x['execution_ns']/1e6 for x in xs),execution_ms_min=min(x['execution_ns']/1e6 for x in xs),execution_ms_max=max(x['execution_ns']/1e6 for x in xs),router_setup_ms_mean=statistics.mean(x['router_setup_ns']/1e6 for x in xs),router_train_ms_mean=statistics.mean(x['router_train_ns']/1e6 for x in xs),close_ms_mean=statistics.mean(x['close_ns']/1e6 for x in xs),recall_mean=statistics.mean(x['recall'] for x in xs),precision_mean=statistics.mean(x['precision'] for x in xs) if all(x['precision'] is not None for x in xs) else None,tp_mean=statistics.mean(x['tp']for x in xs),fp_mean=statistics.mean(x['fp']for x in xs),fn_mean=statistics.mean(x['fn']for x in xs),duplicates_mean=statistics.mean(x['duplicate_pairs']for x in xs),routed_amplification_mean=statistics.mean(x['routed_amplification']for x in xs),index_insert_amplification_mean=statistics.mean(x['index_insert_amplification']for x in xs),performance_valid=all(x['performance_valid']for x in xs),statuses=sorted(set(x['status']for x in xs)),breakdown=b))
(ROOT/'summary.json').write_text(json.dumps(summary,indent=2))
def select(g,d,m,p):return next(x for x in summary if x['group']==g and x['dataset']==d and x['method']==m and x['p']==p and x['metric_level']==1)
lines=['# 原生方法矩阵与 breakdown（2026-11-10）','',
'本轮直接调用原有 JoinOperator / JoinMethod / ConcurrencyManager / WindowState / Index。索引与路由策略未替换，只增加原生打点。此前 generation_range_join_v2 的方法别名实验不参与这轮比较。','',
'## 方法、索引类型与矩阵','',
'方法轴：Shared、Centroid multicast Cluster Join、VSJoin。索引轴：Shared 的 BF/IVF/HNSW，Cluster 分区内 BF/IVF/HNSW，VSJoin 的 Local/Global 独立配置。共享 BF 在现有代码中直接扫描共享窗口；不是每个 worker 一份索引。','',
'共运行 220 个进程隔离的 case，加 25 个明确标为不可执行的 VSJoin 索引配置单元。主并行度 1/2/4/8/16；两组 core 数据为合成 control128（16 维）与真实 NVD/BGE real96（384 维）；扩展组 real600 同为真实缓存前 600 事件。每条事件左右各一条，使用不同 stream-qualified UID，允许跨流同实体匹配。阈值默认 exp(-0.1*L2)>=0.95；主真实窗口 5120 ms，另测 640 ms 过期压力。','',
'core baseline 与 real600 每配置 3 次重复，固定种子打乱顺序；VSJoin 和压力/控制单元仅一次诊断，无性能排名。温启动在计时前用本数据训练两个原生首选路由器；训练成本单列 router_setup/router_train，不把温启动视为在线冷启动证据。另含冷启动、k=1/2/P、多阈值、后台重建、level0/1/2 及 HNSW stub 探测。','',
'真实 operator 回放使用原生 preferred partitioner，左右各一实例，保持每 worker FIFO；同步 Collector 携带显式左右 UID，原子完成数等待所有任务返回。不是完整 StreamEnvironment 图；没有测 StreamingSource、图调度器及独立 sink 队列。执行墙钟包含线程启动、路由/入队、operator 和同步结果收集，初始化、路由器训练、close 单列。sink 收集/去重锁会影响该回放，应结合 sink_collect 行阅读。','',
'环境：Coder user/wza-briskflow；Kunpeng-920/aarch64；affinity 0–23；配额 32 核等价。保留缓冲系数统一设为 1.5，避免默认随 P 增大保留窗口而掩盖过期问题；retention-supplement.json 另测默认系数。','',
'## 已确认的明显问题与修复优先级','',
'| 优先级 | 位置/方法 | 已复现的问题 | 修复方向 |','|---|---|---|---|',
'| P0 | VSJoin | 工厂忽略配置阈值，方法仍用 0.8；真实 real96 precision 约 6.7% | 将阈值与 alpha 绑定到方法，并验证最终阈值契约 |',
'| P0 | Cluster-IVF/HNSW | 分区窗口配一对普通共享 index ID；查询不按 subtask 选择索引，分区路由被索引路径绕过 | 每分区左右本地索引或显式 PartitionedIndex，传递分区身份 |',
'| P0 | Knn/VSJoin Local | insert/erase 不维护成员，查询整个共享 StorageManager；空本地索引也返回记录 | 明确每个索引的 UID 成员与删除所有权 |',
'| P0 | VSJoin Global | 全局命中 UID 仅在当前分区解析，跨分区命中丢失 | 从正确生命周期的全局/跨分区记录视图解析并校验窗口 |',
'| P0 | VSJoin 重建 | 使用墙钟筛选逻辑事件时间，重建后逻辑时间数据被清空 | 使用事件水位线/窗口快照语义，记录 cut 与覆盖范围 |',
'| P0 | ConcurrencyManager replacement | 在途写入丢失，替换后一次写被执行两次 | 修复切换期间写入协议和 shadow 关闭；不能只依赖 shared_ptr |',
'| P0 | Shared BF 过期 | 小窗口、多 worker、固定保留系数时精确 baseline 出现 FN | 依据已完成输入前沿定义安全水位线，不用扩大缓冲系数代替正确性 |',
'| P0 | HNSW range join | query_for_join 是空结果 stub，两个 HNSW probe recall=0 | 实现范围查询或显式拒绝该组合 |',
'| P1 | VSJoin 路由 | factory 返回 LSH adapter，实际 preferred upstream 是 Centroid；apply 内每条记录重新创建路由器并写其他 subtask | 固定路由模型/版本，由实际 owner 处理，不重建未训练路由器 |',
'| P1 | VSJoin 索引配置 | Local/Global 类型字段存在但工厂与重建硬编码 BF/IVF | 按角色分别落实类型与参数，未支持的组合明确拒绝 |',
'| P1 | Shared IVF 参数 | initializeWithStrategyConfig 无条件覆盖显式 nlist/nprobes；本轮请求16/4但实际按窗口重新计算 | 保留显式配置，仅对真正未配置的参数推断默认值 |',
'| P1 | IVF 边界 | query_for_join 使用 sim-threshold>1e-6，与统一 >= 契约不同 | 统一边界/tolerance，并加入精确边界回归 |',
'| P1 | BF 两种布局 | 查询直接走窗口但仍维护工厂生成的共享 Knn/Storage 索引 | 删除不参与候选链路的冗余插入/删除 |',
'| P1 | Shared 性能 | 查询整个期间持有外层共享读锁，输入写锁严重等待；共享窗口快照逐记录复制 | 在正确可见性/过期协议下缩短锁范围与复制，保留共享架构 |','',
'这些是当前实现的诊断结论；本轮没有再次改写算法来制造通过结果。修复后需要重跑同一矩阵。索引替换协议缺陷来自独立受控交错 probe，不据此断言每次正常 VSJoin 回放都触发该竞争。','',
'## 原生方法的实际耗时与质量','',
'600 条真实事件（左右各600），主窗口5120ms，coarse；耗时取三次中位数。Shared-IVF 因显式参数被覆盖仅作有效配置下的实现诊断；Cluster-IVF 不当作有效分区 baseline。','',
'| 方法 | P | 墙钟/ms | Recall | Precision | 重复输出均值 | 有效性 |','|---|---:|---:|---:|---:|---:|---|']
for m in ['shared_bf','shared_ivf','cluster_bf','cluster_ivf']:
 for p in [1,4,16]:
  x=select('real_scale','real600',m,p);lines.append(f"| {m} | {p} | {x['execution_ms_median']:.2f} | {x['recall_mean']:.6f} | {x['precision_mean']:.6f} | {x['duplicates_mean']:.1f} | {'as-shipped, paired quality' if x['performance_valid'] else 'diagnostic: config override' if m=='shared_ivf' else 'diagnostic: wrong topology'} |")
lines += ['','下表在同一 real96 子集上诊断 VSJoin；单次，不能作速度排名。真值 618 对。','', '| P | 墙钟/ms | Recall | Precision | FP | 重复输出 |','|---:|---:|---:|---:|---:|---:|']
for p in [1,2,4,8,16]:
 x=select('core','real96','vsjoin',p);lines.append(f"| {p} | {x['execution_ms_median']:.2f} | {x['recall_mean']:.6f} | {x['precision_mean']:.6f} | {x['fp_mean']:.0f} | {x['duplicates_mean']:.0f} |")
lines += ['','## 共享策略的锁与阶段 breakdown','',
'三次平均累计毫秒，来自真实 real600、P=16、coarse。跨线程 elapsed 可以大于墙钟；父子阶段重叠，不能把全部行加成墙钟。锁 acquire 包含无竞争获取和调度开销，不等于纯 futex 阻塞。','',
'| 阶段 | Shared BF/ms | Shared IVF/ms | Cluster BF/ms | Cluster IVF/ms（无效拓扑） |','|---|---:|---:|---:|---:|']
xs=[select('real_scale','real600',m,16)for m in ['shared_bf','shared_ivf','cluster_bf','cluster_ivf']]
for stage in ['apply','join_write_acquire','join_write_hold','join_read_acquire','join_read_hold','window_insert','window_expire','index_insert','index_erase','state_snapshot','candidate_fetch','window_filter_and_copy','join_function','emit','sink_collect','ivf_rebuild_acquire','ivf_rebuild_hold','ivf_rebuild','ivf_query_acquire','ivf_query_hold','ivf_list_acquire','ivf_list_hold','upstream_route','enqueue','queue_residence']:
 lines.append('| '+stage+' | '+' | '.join(f"{x['breakdown'][stage]['total_ns_mean']/1e6:.3f}"for x in xs)+' |')
lines += ['','共享方法的多核瓶颈已回到真实外层读写锁：读锁覆盖候选查询、匹配后处理与 JoinFunction，写入线程在此期间等待。不能用此前不可变共享快照原型的扩展性代替这条链路。Cluster BF 的速度必须和其路由召回损失一起报告；Cluster IVF 的高召回受错误共享索引影响，不能解读成聚类路由优越。','',
'## 指标正确性、边界与测试限制','',
'新增 NativeJoinBreakdown 直接插入原有函数边界；运行时 level 0/1/2 分别关闭新增计时/粗阶段/加距离与方法相似度函数计时。既有 JoinMetrics 编译开关始终 ON，level0 不是整个工程完全无打点。每个配置一个进程，全局容器不会混合方法；只在 open 前 reset，最终在 worker 与后台线程退出后读快照。','',
'apply 次数与已完成任务、window_insert 与实际插入次数、JoinFunction/emit 与原始输出数均检查一致；读写锁 acquire/hold 次数一致。metric 自测验证确切累计、关闭模式、TLS 并发合并和 pause 排除，ASan/UBSan 与 TSan 通过（仅 collector 自测，不声称原算法的所有线程行为已通过 TSan）。','',
'candidate_fetch 包含方法候选生成和它内部的距离计算；state_snapshot、Local/Global query、UID resolve 是嵌套子阶段。window_filter_and_copy 排除 candidate_fetch 和 JoinFunction。emit 包含同步 collector，sink_collect 为其子阶段。queue_residence 是任务构造完成、获取入队锁之前至 worker 出队的累计时间，因此与 enqueue 有重叠。','',
'level2 的 distance_all 只覆盖被插桩的 ComputeEngine::EuclideanDistance 及 BF/Cluster 相似度函数；不覆盖质心路由器内部自有距离实现，也不是统一纯数学距离核。它可能包含索引重建/方法相似度的不同边界，不能据此横比“全部距离计算效率”。level1 中此项标为不可用。初始化、路由训练、worker启动和close在各case单列；未测的完整图调度与队列阶段不伪造。','',
'旧 similarity_ns 是时间窗口过滤、复制等后处理，不能解释成全部相似度计算时间；旧 sumWithLockWaitNs 混合重叠阶段不能作为总耗时。本轮不采用其求和口径，也不把按输出采样的旧 e2e 解释成按输入延迟百分位。','',
'## 修复后的正式矩阵准入规则','',
'1. Shared：BF/IVF/HNSW（仅在真实实现支持时）；确认左右各一份共享索引/窗口，显式参数必须生效。','2. Cluster：BF/IVF/HNSW 每分区索引；共同的路由模型/版本、cold/warm、k=1/2/P，记录复制/重复成本；验证索引不会绕过分区。','3. VSJoin：Local 与 Global 类型分别配置；对未实现组合显式 unsupported；验证单一 owner、Local/Global 覆盖、事件时间、切换与在途写入。','4. 每种组合测 P=1/2/4/8/16；精确 Shared-BF 需 TP=真值、FP=FN=0；近似策略同时记录 recall/precision，阈值过滤不允许虚假 FP。','5. 冷启动、滑窗过期、流速偏斜/排队乱序、边界相似度、跨分区命中与重建切换独立压力测试。通过拓扑/配置/完成/质量准入后，才进行更大数据、多次预热重复及性能排名。','',
'## 复现与证据','',
'主数据：matrix/matrix-audited.json；245个实测或阻塞单元（220运行＋25不支持配置）；summary.json 为分组统计；full-breakdown.md 含所有分组阶段；index-audit.log / contracts-probe.log 为受控问题复现；retention-supplement.json 对比固定/默认保留系数。','',
'代码：sageFlow/test/method_matrix/；打点：include/utils/metrics/native_join_breakdown.h；源快照/补丁与被测 so、exe、数据文件的 SHA256 见 source_manifest.json 和 matrix/manifest.json。没有把 prepared fallback 用作 live 证据，也没有修改论文或发布服务。','',
'```sh','source /root/icpp-demo/deployment/env.sh','cd /root/icpp-demo/sageFlow','cmake --build build --target sageflow -j 4',
'g++ -std=c++20 -O2 -pthread -DSAGEFLOW_ENABLE_METRICS=1 -Iinclude -Ivendor/spdlog/include -Ivendor/fmt/include test/method_matrix/native_method_replay.cpp -Lbuild/lib -lsageflow -Wl,-rpath,/root/icpp-demo/sageFlow/build/lib -o /tmp/briskflow-native-method-replay',
'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 0-23 python test/method_matrix/run_matrix.py --output /root/icpp-demo/deployment/reviews/2026-11-10-native-methods/matrix',
'python test/method_matrix/summarize_matrix.py /root/icpp-demo/deployment/reviews/2026-11-10-native-methods','```','',
'输入 .bin/.npy 为已缓存真实数据子集或显式合成正确性夹具；用源缓存重新生成时遵循 manifest 中 UID/时间规则。诊断矩阵没有完整图集成/长时稳态/峰值RSS证据，不声称这些已验证。']
(ROOT/'report.md').write_text('\n'.join(lines)+'\n')
full=['# 所有原生方法分组的阶段累计统计','', '单位 ms，三次重复取均值；压力/metric控制/VSJoin仅一次。累计 elapsed 不等于墙钟；嵌套行不相加。','']
for x in summary:
 full += [f"## {x['group']} / {x['dataset']} / {x['method']} / p={x['p']} / k={x['multicast_k']} / cold={x['cold']} / level={x['metric_level']} / threshold={x['threshold']}", '',f"repetitions={x['repetitions']}; wall median={x['execution_ms_median']:.3f}ms; recall={x['recall_mean']:.6f}; precision={x['precision_mean']}; eligible={x['performance_valid']}",'','| 阶段 | 调用数均值 | 累计ms均值 |','|---|---:|---:|']
 for k,v in x['breakdown'].items():full.append(f"| {k} | {v['calls_mean']:.1f} | {v['total_ns_mean']/1e6:.4f} |"if v else f'| {k} | — | unavailable |')
 full += ['',f"router setup/train/close mean ms: {x['router_setup_ms_mean']:.3f} / {x['router_train_ms_mean']:.3f} / {x['close_ms_mean']:.3f}",'']
(ROOT/'full-breakdown.md').write_text('\n'.join(full))
print('Validated',len(rows),'cases;',Counter(x['status']for x in rows))
for m in ['shared_bf','shared_ivf','cluster_bf','cluster_ivf']:
 print(m,[(p,round(select('real_scale','real600',m,p)['execution_ms_median'],2),round(select('real_scale','real600',m,p)['recall_mean'],6))for p in [1,4,16]])
