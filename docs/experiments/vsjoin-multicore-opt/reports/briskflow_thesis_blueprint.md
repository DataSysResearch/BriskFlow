# BriskFlow（SageFlow）项目全景解析、配置手册与研究生大论文创新/实验规划

> [!NOTE]
> 本文档基于对本机 Codex 全部相关会话记录（`01a1aae6`、`01a1aaa5`、`01a18193`、`019dfdd5`）、7 份远端实验审计报告、`E:\Codex\BriskFlow` 与 `E:\Codex\icpp-demo` 源码/论文文档，以及 2020–2026 年多核流式连接与高维向量检索引擎前沿文献的系统梳理编写而成。

---

## 一、Codex 会话上下文与项目演进全景

### 1.1 项目定位与四仓库生态

**BriskFlow**（本地目录 [`E:\Codex\BriskFlow`](file:///E:/Codex/BriskFlow)，远端仓库名为 `sageFlow`，上游源为 `DataSysResearch/BriskFlow` / `intellistream/sageFlow`）是一个面向实时大模型中间件的**向量原生 C++20 流式处理引擎**。当前项目同时承载两条研究/产出线：

1. **ICPP '26 Demo 论文线（BriskSnapshot）**：[main.tex](file:///E:/Codex/BriskFlow/docs/paper-icpp-demo/acmart-primary/main.tex)，展示以 `SAGE` 为外层流式 AI 编排、以 `BriskFlow` 常驻向量窗口 Join 为内核、输出有界证据契约（Bounded Evidence Contract）并对接供应商无关 LLM 的实时漏洞情报分析演示系统（NVD 2024-Q1 + `BAAI/bge-small-en-v1.5` 384 维向量）。
2. **多核高吞吐流式向量 Join 主研究线（VSJoin）**：工作论文草稿 [main.pdf](file:///E:/Codex/BriskFlow/docs/research-paper-High_Throughput_Streaming_Vector_Similarity_Joins_on_Multicore_Processors/main.pdf)（*High-Throughput Streaming Vector Similarity Joins on Multicore Processors*，14 页，2026-04-22 草案，图表尚为占位符）以及 2026 年 11 月在 Coder 远端 ARM64 容器上开展的**深度架构审计、公平基线重构与增量冻结量化剪枝实验**。

完整工作区包含 4 个协同仓库（远端位于 `/root/icpp-demo/`，本地位于 `E:\Codex\`）：

| 目录（远端 / 本地） | 角色与职责 | 说明 |
|---|---|---|
| `SAGE/` | 外层流式 AI 编排与服务运行时 | 注册长生命周期 `SageFlowSnapshotService`，串联 Query → Insight → Contract → Generator |
| `sageFlow/`（本地 `BriskFlow/`） | C++20 向量流 Join 运行时、索引与 pybind11 绑定 | 核心研究代码，提供 `StreamEnvironment` 原生流图与 `PersistentVectorJoinRuntime` 常驻入口 |
| `sage-examples/` | Demo pipeline、公开 NVD 数据集、BGE 缓存与基准脚本 | `apps/src/sage/apps/sageflow_service_demo/` 含 adapter、models、benchmark 脚本 |
| `brisksnapshot-ui/` | React/Vite 前端控制台与 Python Live Backend | 端口 `4173`（前端/代理）、`8765`（后端）、`8766`（本地 BGE CPU Embedding API） |

### 1.2 Codex 开发与实验演进时间线（2026-11-05 → 2026-11-30）

在 Coder 远端 ARM64 容器（Kunpeng-920 / openEuler 24.03 LTS-SP3，32 核配额，实验固定 affinity `0-23`）上，Codex 围绕 BriskFlow 完成了 **6 个递进阶段**的严格工程审计与实证研究：

```mermaid
flowchart TD
    S0["Stage 0: codex/coder-demo (11-05)\nARM64 容器部署、CPUID 补丁、BGE CPU 服务验收"]
    S1["Stage 1: 架构与并发审查 (11-05)\n暴露 8 项 P1 正确性缺陷：close 截断、RR 步长 2、\nLocal 串读共享库、阈值忽略、双写丢写、墙钟淘汰"]
    S2["Stage 2: codex/vsjoin-runtime-repair (11-09~10)\n重构常驻入口 generation_range_join_v2 + 细粒度 Metrics\nP=16 加速 12.2~14.3x (100% Exact)，但三角不等式剪枝<1%"]
    S3["Stage 3: 原生方法矩阵诊断 (11-10)\n245 单元实测：旧 Shared 读锁包住扫描导致 P=16 写锁等待 5.9s;\nCluster-IVF 绕过分区; HNSW query_for_join 为空 stub"]
    S4["Stage 4: codex/vsjoin-owned-local-global &\ncodex/vsjoin-fair-shared-baselines (11-26)\n对齐 32 槽不可变块 + 锁外计算 + 完成水位线\n关键发现：Shared BF 降至 91.5ms，与 VSJoin(92.1ms) 打平！"]
    S5["Stage 5: codex/vsjoin-sealed-ranges (11-30, commit 9fdde66)\n阈值提前退出距离核 + 序号增量冻结段 + 整数下界量化剪枝\n12.8s 窗口 P=16：231.55ms vs Shared BF 483.16ms (2.09x, 100% Recall)"]

    S0 --> S1 --> S2 --> S3 --> S4 --> S5
```

> [!IMPORTANT]
> **Codex 实证阶段揭示的 4 个核心科学事实（大论文立意必须直面，不可回避）：**
> 1. **“锁外计算 + 不可变块”抹平了传统共享锁劣势**：旧版 Shared BF 在 16 核慢至 `1,648 ms` 是因为外层 `join_rw_mutex_` 读锁包住了整个距离扫描（写锁获取累计等待 `20,600 ms`）。改成 32 槽 append-only 不可变块（`shared_ptr` 保活 + 锁内取可见长度 + 锁外算距离 + 后到达序号负责输出）后，Shared BF 直接暴跌至 **`91.54 ms`**（[公平对照报告](file:///C:/Users/Pc/.codex/visualizations/2026/11/05/01a1aae6-3fde-7390-ab9e-ca9d5e278bab/briskflow-vsjoin-fair/report.md)）。
> 2. **单纯按 worker 分片在中等规模下无净收益**：16 核、1.6s 窗口下，VSJoin 分片将累计写入耗时从 `6.35 ms` 降到 `2.86 ms`，但每次精确查询需跨分片取快照，快照耗时反而从 `10.15 ms` 升至 `24.92 ms`；即使在最新的 `codex/vsjoin-sealed-ranges` 分支上，将相同的量化冻结层接到单一共享写尾（`228.33 ms`）仍与多写分片 VSJoin（`231.55 ms`）持平（[增量冻结量化报告](file:///C:/Users/Pc/.codex/visualizations/2026/11/05/01a1aae6-3fde-7390-ab9e-ca9d5e278bab/briskflow-vsjoin-sealed-ranges/report.md)）。
> 3. **高维窗口下，真正的瓶颈是候选距离验证而非短锁**：12.8s 窗口、P=16 下，候选查询占算子总时间 **89%**（604 万次 384 维距离验证）；提前退出核降耗 18.2%，增量冻结+整数下界量化把精确验证降至 78.7 万次（剪掉 87%），带来 **2.09×** 真实加速，但**低阈值（0.90）高命中率场景下量化剪枝收益衰减**。
> 4. **端到端系统存在严重的跨语言与收集器瓶颈**：Dense 负载下 C++ 引擎耗时仅 `0.06s`，但 Python 结果物化（object conversion）耗费 `1.05s`（17×）；原生回放中同步结果收集器（`sink_collect`）在 1.6s 窗口占 `apply` 耗时的 **22–24%**（[指标报告](file:///C:/Users/Pc/.codex/visualizations/2026/11/05/01a1aae6-3fde-7390-ab9e-ca9d5e278bab/briskflow-metrics/report.md)）。

---

## 二、BriskFlow 完整配置方法手册

本节汇总了从远端容器接入、离线/ARM64 编译、多组件服务部署、算法 TOML/C++/Python 参数配置，到基准实验与并发正确性验收的全套操作方法。

### 2.1 远端开发与 Coder 容器接入配置

- **Coder 平台地址**：`https://coder-9450.sage.org.ai/`（注：11-26 后域名由旧地址 `coder.sage.org.ai:9450` 迁移至此）。
- **远端工作区与 SSH 主机**：工作区 `user/wza-briskflow`，SSH 别名 `main.wza-briskflow.user.coder`，容器用户 `root`，根目录 `/root/icpp-demo`。
- **硬件与 OS**：Huawei Kunpeng-920（aarch64 ARM64），openEuler 24.03 LTS-SP3，GCC 12，CMake 3.29.6，Node.js 22.23.4，容器配额 32 核等价。

```powershell
# 1. 本机 Windows PowerShell 安装并登录 Coder CLI（如会话过期需重新登录）
winget install --id Coder.Coder --exact
$env:Path += ";C:\Program Files\Coder\bin"
& 'C:\Program Files\Coder\bin\coder.exe' login https://coder-9450.sage.org.ai/
& 'C:\Program Files\Coder\bin\coder.exe' list
& 'C:\Program Files\Coder\bin\coder.exe' config-ssh --no-wildcard

# 2. SSH 进入容器或用 VS Code Remote-SSH 打开四仓库工作区
& 'C:\Program Files\Coder\bin\coder.exe' ssh user/wza-briskflow
code --remote ssh-remote+main.wza-briskflow.user.coder /root/icpp-demo/icpp-demo.code-workspace

# 3. 端口转发访问 BriskSnapshot Web UI（仅需转发 4173，前端 Vite 同源代理后端 8765）
ssh -N -L 14173:127.0.0.1:4173 main.wza-briskflow.user.coder
# 浏览器访问 http://127.0.0.1:14173
```

### 2.2 环境变量、离线依赖与 CMake 编译配置

容器环境无法直连 GitHub，因此采用 **Vendor 离线源码注入**（`FETCHCONTENT_SOURCE_DIR_*`）+ 双 Python 虚拟环境隔离（核心环境 `.venv` Python 3.11；BGE CPU 推理环境 `.embedding-venv` Python 3.12）。详细脚本见 [build-remote.sh](file:///E:/Codex/icpp-demo/coder-deployment/build-remote.sh)、[env.sh](file:///E:/Codex/icpp-demo/coder-deployment/env.sh) 与 [README.md](file:///E:/Codex/icpp-demo/coder-deployment/README.md)。

```bash
# 1. 加载远端统一运行时环境（设置 PYTHONPATH, LD_LIBRARY_PATH, 端口, 线程数等）
source /root/icpp-demo/deployment/env.sh

# 2. 完整 CMake 配置与编译（关闭测试以加速绑定构建，强制使用 .venv Python ABI 与离线 vendor）
cmake -S /root/icpp-demo/sageFlow -B /root/icpp-demo/sageFlow/build \
  -DBUILD_PYTHON_BINDINGS=ON \
  -DBUILD_TESTING=OFF \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DSAGEFLOW_ENABLE_METRICS=ON \
  -DENABLE_GPERFTOOLS=OFF \
  -DPYBIND11_FINDPYTHON=ON \
  -DPython3_EXECUTABLE="/root/icpp-demo/.venv/bin/python" \
  -DCMAKE_DISABLE_FIND_PACKAGE_pybind11=TRUE \
  -DFETCHCONTENT_SOURCE_DIR_ARGPARSE="/root/icpp-demo/vendor/argparse" \
  -DFETCHCONTENT_SOURCE_DIR_FMT="/root/icpp-demo/vendor/fmt" \
  -DFETCHCONTENT_SOURCE_DIR_SPDLOG="/root/icpp-demo/vendor/spdlog" \
  -DFETCHCONTENT_SOURCE_DIR_TOMLPLUSPLUS="/root/icpp-demo/vendor/tomlplusplus" \
  -DFETCHCONTENT_SOURCE_DIR_PYBIND11="/root/icpp-demo/vendor/pybind11"

# 3. 增量编译 Python 扩展或 C++ 核心库
cmake --build /root/icpp-demo/sageFlow/build --target _sage_flow -j 4
cmake --build /root/icpp-demo/sageFlow/build --target sageflow -j 4
```

**关键构建与平台注意事项**：
- **ARM64 兼容性**：原版 [`src/compute_engine/simd_distance.cpp`](file:///E:/Codex/BriskFlow/src/compute_engine/simd_distance.cpp) 无条件 `#include <cpuid.h>`，在 ARM64 需通过补丁加上 `#if defined(__x86_64__)` 条件编译，目前退回标量路径（**这也是大论文极佳的 NEON/SVE 硬件加速切入点**）。
- **Conda `libstdc++` 兼容**：本地或 x86 Ubuntu 环境若在 Conda 下编译 C++20（GCC 11+），[`build.sh`](file:///E:/Codex/BriskFlow/build.sh) 会检查 `GLIBCXX_3.4.30` 并更新 `libstdcxx-ng` 或设置系统 `LD_LIBRARY_PATH`。
- **x86 Linux 一键依赖安装**：`sudo ./scripts/install-deps.sh && source /etc/profile.d/mkl.sh`。

### 2.3 服务启停、Embedding 与 LLM 接入配置

```bash
# 服务生命周期管理（统一托管 4173 前端 / 8765 后端 / 8766 BGE Embedding）
bash /root/icpp-demo/deployment/start.sh
bash /root/icpp-demo/deployment/status.sh
bash /root/icpp-demo/deployment/stop.sh

# 接入 OpenAI-compatible 外部 LLM（不写入源码，使用 600 权限私有文件）
cp /root/icpp-demo/deployment/llm.env.example /root/icpp-demo/deployment/llm.env
chmod 600 /root/icpp-demo/deployment/llm.env
# 填写 SAGEFLOW_DEMO_LLM_BASE_URL / SAGEFLOW_DEMO_LLM_MODEL / SAGEFLOW_DEMO_LLM_API_KEY
# 注意保持 BRISKSNAPSHOT_ALLOW_TEMPLATE_LLM=0（禁止用模板伪装真实生成）
```

核心环境变量（见 [env.sh](file:///E:/Codex/icpp-demo/coder-deployment/env.sh)）：
- `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS`：压测时务必设为 **`1`**（避免 BLAS/OpenMP 隐式线程与 Join worker 抢核）。
- `SAGEFLOW_DEMO_EMBEDDING_BASE_URL=http://127.0.0.1:8766/v1`，`SAGEFLOW_DEMO_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`。
- `BRISKSNAPSHOT_DEMO_CONFIG=/root/icpp-demo/deployment/config.json`。

### 2.4 算法与策略配置体系（TOML + C++ `JoinStrategyConfig` + 新分支扩展参数）

BriskFlow 的 Join 策略由**四个正交维度**组合实例化（定义见 [`join_strategy_config.h`](file:///E:/Codex/BriskFlow/include/operator/utils/join_strategy_config.h)、[`join_strategy_schema.toml`](file:///E:/Codex/BriskFlow/config/join_strategy_schema.toml)、[`vsjoin_strategy.toml`](file:///E:/Codex/BriskFlow/config/vsjoin_strategy.toml)）：

| 配置维度 | 可选值 | 关键约束与注意事项 |
|---|---|---|
| `algorithm` | `bruteforce`, `ivf`, `hnsw`, `hdr_tree`, `lsh`, `clustered_join`, `s3j`, `vsjoin` | ⚠️ 原生 `hnsw` 的 `query_for_join` 当前为空实现（recall=0），常驻 v2 入口已显式拒绝 |
| `partition_strategy` | `round_robin`, `key_hash`, `vector_hash`, `lsh`, `centroid` | `round_robin` 必须配 `shared` 状态；`centroid` 用于 `clustered_join`/`s3j` |
| `window_state_type` | `shared`, `partitioned`, `two_tier`, `partitioned_vector` | `two_tier` 与 `partitioned_vector` 在旧主干存在同步压缩/深拷贝缺陷 |
| `index_strategy` | `shared`, `partitioned` | 需确认底层索引实际按分区隔离，而非共享 `StorageManager` 全扫 |

**两类核心运行时配置口径（务必区分，切勿混用实验结果）**：

1. **原生 C++ `JoinOperator`（研究主干，含最新 `codex/vsjoin-sealed-ranges` 分支）**：
   - 相似度定义：`sim = exp(-similarity_alpha * L2_distance)`（默认 `similarity_alpha = 0.1`；对单位归一化向量 `L2 ∈ [0, 2]`，`exp(-0.1*2) ≈ 0.8187`，因此**阈值 `0.5` 会几乎全匹配**，有选择性的实验应使用 `0.95` 或 `0.98`，或调大 `alpha` / 采用余弦相似度显式转换）。
   - **最新 `codex/vsjoin-sealed-ranges`（commit `9fdde66`）新增关键配置**：
     - `vsjoin_global_layout = "quantized"`（显式开启序列增量冻结段 + 紧凑整数下界剪枝；默认保留旧整窗重建对照）
     - `vsjoin_global_index_type = "bruteforce"`（配合量化下界过滤 + 精确复核达到 100% Exact Recall）
     - `use_completed_watermarks = true`（启用基于完成水位线的安全过期与优化后 Shared/VSJoin 快速路径）
   - 经典 VSJoin 参数：`vsjoin_multicast_k`、`vsjoin_rebuild_interval_ms`、`vsjoin_rebuild_threshold`、`vsjoin_local_index_type`、`vsjoin_num_hash_functions`、`vsjoin_boundary_threshold`。
   - IVF / HNSW / S3J / HDR-Tree 参数：`ivf_nlist`、`ivf_nprobes`、`hnsw_m`、`hnsw_ef_construction`、`hnsw_ef_search`、`s3j_num_centroids`、`s3j_adapt_interval_ms`、`hdr_projected_dim`。

2. **Python 常驻服务入口 `PersistentVectorJoinRuntime`（`codex/vsjoin-runtime-repair` 后的 `generation_range_join_v2`）**：
   - 通过 `sage_flow._sage_flow.PersistentVectorJoinRuntime(...)` 创建，关键参数：`dim`, `join_method`, `similarity_threshold`, `window_size_ms`, `queue_capacity`, `parallelism`, `metrics_mode` (`"off"` / `"coarse"` / `"detailed"`)。
   - **必须调用 `drain(timeout_ms)` 完成屏障**，不可仅看 `queued_left/right == 0` 即 `close()`；结果读取应使用游标累加实际返回批大小并显式 `ack` 释放内存。

### 2.5 远端分支索引与标准基准/正确性复现命令

| 远端分支名（`/root/icpp-demo/sageFlow`） | 核心内容与用途 |
|---|---|
| `codex/coder-demo` | ARM64 初始部署基线、ICPP Demo 可运行版本 |
| `codex/vsjoin-runtime-repair` | `generation_range_join_v2` 常驻内核 + `PersistentJoinMetrics`（off/coarse/detailed） |
| `codex/vsjoin-owned-local-global` | 原生 `JoinOperator` 分片独占 Local + 后台发布 Global 实现 |
| `codex/vsjoin-fair-shared-baselines`（`71a956d`） | 对齐 32 槽不可变块与锁外计算的 Shared BF / Shared IVF 公平对照基线 |
| `codex/vsjoin-sealed-ranges`（`9fdde66`） | **当前最先进研究分支**：阈值提前退出距离核 + 按序号增量冻结段 + 整数下界量化剪枝 |

**标准复现与验证命令**：

```bash
# A. 常驻运行时多核基准（固定 CPU affinity、单线程 BLAS、开启/关闭打点对照）
source /root/icpp-demo/deployment/env.sh
cd /root/icpp-demo/sage-examples
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 0-23 \
  python -m sage.apps.sageflow_service_demo.benchmark_persistent_runtime \
  --dataset data/icpp_demo/nvd_2024_q1_3k \
  --output /tmp/briskflow-profile \
  --threshold 0.95 --window-ms 5120 --parallelism 1,2,4,8,16 --metrics-mode coarse

# B. 原生 JoinOperator 方法矩阵回放（C++ 直测，隔离 Python 绑定开销）
cd /root/icpp-demo/sageFlow
cmake --build build --target sageflow -j 4
g++ -std=c++20 -O2 -pthread -DSAGEFLOW_ENABLE_METRICS=1 \
  -Iinclude -Ivendor/spdlog/include -Ivendor/fmt/include \
  test/method_matrix/native_method_replay.cpp \
  -Lbuild/lib -lsageflow -Wl,-rpath,/root/icpp-demo/sageFlow/build/lib \
  -o /tmp/briskflow-native-method-replay
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 0-23 \
  python test/method_matrix/run_matrix.py --output /tmp/native-matrix

# C. 正确性与并发安全回归（NumPy float64 Oracle + ASan/UBSan + TSan）
python -m pytest -q -o addopts='' /root/icpp-demo/sageFlow/test/persistent_runtime
python -m pytest -q -o addopts='' /root/icpp-demo/sage-examples/apps/tests/sageflow_service_demo
```

---

## 三、流式向量相似性连接并行优化方案调研（2020–2026 前沿全景）

多核流式向量相似性连接位于**“多核流处理系统”**、**“动态并发向量索引”**与**“硬件感知高维距离计算”**三大领域的交叉点。结合最新顶会成果（SIGMOD、VLDB、OSDI、SOSP、ICDE、CIDR、DEBS），可将并行优化方案系统划分为四个层次：

### 3.1 四维并行优化技术谱系

| 优化层次 | 代表性工作（顶会/年份） | 核心并行思想与机制 | 对 BriskFlow 的直接启示 |
|---|---|---|---|
| **L1. 多核流连接并发架构与状态管理** | **Low-Latency Handshake Join** (VLDB'14)<br>**PIM-Tree / Parallel Index Stream Join** (SIGMOD'20)<br>**ScaleJoin** (IEEE TPDS / ScaleGate)<br>**SplitJoin** (USENIX ATC / Top-down)<br>**BriskStream** (SIGMOD'19, RLAS)<br>**Adaptive Distributed Stream Join** (SIGMOD'24) | 1. 消除全局读写大锁：使用无锁队列（ScaleGate / SPSC 矩阵）、逻辑时间戳/序号单向责任归属（消除重复与 QIQ 双查）。<br>2. 存储与探测解耦（SplitJoin）、Delta Buffer + 异步合并（PIM-Tree / LSM 思想）。<br>3. **Epoch-Based Reclamation (EBR)** 与安全 **RCU** 替代共享引用计数原子争用。<br>4. **NUMA 感知调度（BriskStream RLAS）**：减少跨 Socket 远端内存访问导致的 work inflation。 | BriskFlow 已实现 SPSC 矩阵与 32 槽不可变块锁外扫描，但仍依赖 `std::shared_ptr` 原子引用计数和单一元数据互斥锁；尚缺 **EBR 无原子计数生命周期管理** 与 **Kunpeng-920 多 NUMA 节点本地化分片调度**。 |
| **L2. 动态流式向量索引与并发更新** | **FreshDiskANN** (2021, StreamingMerge)<br>**SPFresh** (SOSP'23, LIRE 协议)<br>**VectraFlow** (CIDR'25, Brown)<br>**Quake** (OSDI'25, 自适应多级分区)<br>**LSM-Vec** (2026, Graph-LSM 解耦)<br>**S3J** (DEBS'23, 自适应质心流连接) | 1. **增量原位/边界再平衡（SPFresh LIRE）**：分区裂变仅迁移受影响的边界点，消除全库重建。<br>2. **代价模型驱动的动态分区与核内并行（Quake, OSDI'25）**：结合分区大小、访问热度与 NUMA 内存带宽，动态决定 split/merge 及查询探测参数（延迟降 1.5–38×，更新降 4.5–126×）。<br>3. **图拓扑与向量载荷解耦（LSM-Vec, 2026）**：避免图边更新重写高维向量。<br>4. **双层 Write-Delta + Immutable Sealed Segments**：天然契合滑动窗口过期（整段淘汰，O(1) 回收）。 | BriskFlow 11-30 的“按序号冻结不可变段”与 FreshDiskANN/LSM-Vec 异曲同工，但尚未结合 **Quake 式代价模型自适应分区/探测** 与 **滑动窗口自然过期免迁移分裂（Zero-Migration Split）**，也未补齐**并发图索引（Segment-HNSW / Vamana）范围查询**。 |
| **L3. 高维距离剪枝、量化与内存布局** | **ADSampling** (SIGMOD'23, Gao & Long)<br>**RaBitQ / Extended RaBitQ** (SIGMOD'24 & '25)<br>**PDX & PDX-BOND** (SIGMOD'25, CWI)<br>**IVF-PQ FastScan / Quicker ADC** (FAISS/ScaNN) | 1. **列式分块布局（PDX, SIGMOD'25）**：类似关系型 PAX，把一个 Block 内多条向量按**维度垂直存储（Dimension-major）**，使维度提前剪枝（ADSampling / BSA / BOND）从随机跳读变为连续 SIMD 扫描，实现 **2–7×** 加速，且 `PDX-BOND` 无需离线旋转，极适合流式更新。<br>2. **理论误差有界量化（RaBitQ, SIGMOD'24/25）**：随机旋转 + 1~4 bit 量化配合 FastScan LUT 位运算，给出**严格概率/确定误差下界**，内存占用压减 8–32×，大幅缓解多核内存带宽墙。<br>3. **维度渐进采样早停（ADSampling, SIGMOD'23）**：通过正交旋转均衡各维方差，前 10–20% 维度即可剪掉绝大多数非近邻。 | **这是 BriskFlow 最大的性能突破口！** 目前 `codex/vsjoin-sealed-ranges` 仍用水平布局（AoS）+ 朴素标量量化 + 标量循环（无 ARM NEON / AVX-512）。将其升级为 **PDX 列式冻结段 + RaBitQ/SQ 双模下界 + ARM NEON/SVE & AVX-512 SIMD 批核**，可在 16–64 核内存带宽受限场景下再获数量级提升！ |
| **L4. 体系结构微架构与端到端协同** | **微批 GEMM/SIMD 距离核**<br>**无锁 Batch Collector + 零拷贝跨语言接口（Arrow / Buffer Protocol）**<br>**异构卸载（CPU+GPU / Ascend NPU）** | 1. **微批（Micro-batch）查询**：将 $M$ 条查询与冻结段内 $N$ 条向量转为近似 GEMM / 矩阵块乘（或 $4\times 4$ 寄存器分块 SIMD），把内存受限（Memory-bound）转为计算密集（Compute-bound），大幅提升算术强度与 L1/L2 缓存复用率。<br>2. **批提交输出**：用每 worker 局部缓冲 + 无锁环形槽替换同步互斥 `sink_collect`。<br>3. **零拷贝 Arrow/NumPy 列式交互**：消除 Python 逐条对象构造开销（17× 瓶颈）。 | 直接解决 BriskFlow 实测中 **Kunpeng-920 无 NEON 优化**、**1.6s 窗口 `sink_collect` 占 24%** 以及 **Dense 负载 Python 物化耗时 17 倍于 C++ 引擎** 的三大真实系统痛点。 |

### 3.2 关键技术抉择：为什么“共享不可变段”与“语义分片”并不对立？

结合 Codex 11-26 与 11-30 的实测结果，我们可以画出多核流式向量 Join 的**工作区间相图（Operating Regime Phase Diagram）**——这本身就是大论文极具学术深度的理论贡献：

```mermaid
flowchart LR
    subgraph R1 ["区间 I：小/中窗口 + 中低核数 (W≤5K, P≤16)"]
        A1["瓶颈：候选距离计算 + 内存带宽\n短写锁开销极小 (<1%)"] --> B1["最优解：共享写尾 + 增量冻结段\n+ PDX/RaBitQ SIMD 剪枝"]
    end
    subgraph R2 ["区间 II：大窗口 + 高核数/多 NUMA (W≥50K, P=32~128)"]
        A2["瓶颈：全窗扫描 O(W) 撞内存带宽墙\n+ 跨 NUMA 写锁/缓存行乒乓"] --> B2["最优解：NUMA 感知两级语义分区\n+ 冻结段内粗细两级剪枝 + 零迁移分裂"]
    end
    subgraph R3 ["区间 III：高偏斜 Zipf / 语义漂移 / 变选择度流"]
        A3["瓶颈：热点核尾延迟飙升\n低阈值下量化过滤退化"] --> B3["最优解：代价感知自适应门控\n(动态开关量化/路由预算/版本化分裂)"]
    end
```

---

## 四、研究生大论文深度诊断：现有缺口与升级思路

对照硕士/博士研究生大论文（通常要求 **体系完整、问题深刻、3–4 个逻辑递进的创新点、理论分析+系统实现+充分的对比/消融/扩展/微架构实验**），当前项目存在 **5 个必须补齐的关键缺口**：

1. **论文草稿与真实代码的“两张皮”脱节**：4 月份的 14 页草稿 [main.pdf](file:///E:/Codex/BriskFlow/docs/research-paper-High_Throughput_Streaming_Vector_Similarity_Joins_on_Multicore_Processors/main.pdf) 提出了 P1–P4（两级质心分区、负载感知路由、版本化在线分裂、零拷贝微批），但**全部图表都是 Placeholder**，且与 11 月份在 Coder 上实际跑出 2.09× 加速的 `codex/vsjoin-sealed-ranges`（增量冻结 + 量化下界剪枝）架构路径并不一致。大论文必须将两条线**统一为一个自洽、全部代码落地且有实测数据支撑的完整架构**。
2. **核心归因缺口（11-30 消融暴露的尖锐问题）**：在 3K 数据、16 核下，“增量量化 + 共享写入（228.33 ms）” 甚至略快于“多写分片 VSJoin（231.55 ms）”。如果不扩展到更大窗口（10K–200K 活跃向量）、更高并行度（P=32/64、跨 NUMA Socket）和倾斜/漂移负载，审稿人/答辩专家一定会追问：**“既然共享写入+冻结段就够快，你的分区并发架构意义何在？”**
3. **高维索引与选择度退化缺口**：
   - 当前标量量化在阈值降至 `0.90` 时退化到与 BF 持平；
   - `HNSW` 范围连接仍是空 stub（recall=0），缺少图索引基线对比；
   - 缺少真正能在 100% 精确模式与 ≥99% 近似模式间平滑切换的现代剪枝/布局技术（PDX + RaBitQ + SIMD）。
4. **微架构与硬件并行深度不足**：在 Kunpeng-920 上运行的是标量距离循环（无 ARM NEON/SDOT/SVE），x86 上也未实现微批寄存器分块与预取，且未采集 `perf` 硬件计数器（IPC、L1/L2/LLC Miss、DRAM 带宽、跨 NUMA 访存、futex 阻塞时间），难以在系统/并行计算方向大论文中体现硬核体系结构功底。
5. **数据集规模、真实双流语义与端到端闭环不足**：现有实验多为 3,000 条 NVD 向量左右镜像自连接（最大仅循环 9,000 条），缺乏多领域/多维度标准向量基准（128D–1536D、10 万–100 万级流）、真实异源双流、长期稳态 RSS 内存监控、通用 `StreamEnvironment` 水位线传递，以及打通 Python/SAGE 端到端低开销物化。

---

## 五、研究生大论文建议方案：题目定位、创新点设计与章节架构

### 5.1 建议大论文题目方向（供选）

- **偏并行系统与数据库内核（推荐，最贴合当前硬核积累）**：
  《面向多核处理器的高吞吐流式向量相似性连接并行优化研究与实现》
- **偏大模型中间件与端到端系统（结合 ICPP Demo 与 SAGE）**：
  《面向实时大模型中间件的并行流式向量窗口连接引擎设计与优化》

### 5.2 四个递进式核心创新点设计（从并发内核 → 剪枝与 SIMD → 倾斜漂移分区 → 端到端闭环）

```mermaid
flowchart TB
    I4["创新点 4：端到端零拷贝流式 AI 协同架构\n(Batch Ring Collector + Arrow 零拷贝绑定 + 有界快照契约)"]
    I3["创新点 3：多核/NUMA 感知的两级语义路由与零迁移在线演化\n(代际界限验证 + 负载感知预算多播 + 窗口自然过期免迁移分裂)"]
    I2["创新点 2：面向冻结段的列式布局与代价自适应双模 SIMD 剪枝\n(PDX 垂直分块 + SQ/RaBitQ 误差有界下界 + 选择度门控 + NEON/AVX 微批核)"]
    I1["创新点 1：确定性锁外并发状态与安全水位线生命周期协议\n(序号归属单次发射 + 增量冻结段 + Epoch/EBR 零原子计数回收 + 形式化完成屏障)"]

    I1 --> I2 --> I3 --> I4
```

#### 创新点一：面向滑动窗口向量连接的“锁外计算 + 增量冻结段”确定性并发与安全生命周期协议（解决并发正确性与锁竞争）
- **针对痛点**：传统共享可变索引（如旧版 QIQ 全局读写锁）在高并行度下写锁饥饿（P=16 写等占比 >90%），而简单取消全局锁又会引发漏召回、重复输出、在途写入丢失、乱序提前淘汰（FN）和关闭截断。
- **核心技术创新**：
  1. **全局输入序号单向归属不变量（Sequence-Ordered Single-Emission Invariant）**：规定任意满足窗口与相似度条件的匹配对 `(l, r)` 严格由**插入序号较大的一侧**在查询时发现并输出，从协议层彻底消除 QIQ 二次查询与多播重复验证，保证多核乱序执行下结果集与单线程精确 Oracle 逐对一致（100% 确定性）。
  2. **双层 Write-Tail + 按序号增量冻结不可变段（Sequence-Sealed Immutable Segments）**：新记录短暂持轻锁写入 32/64 槽 append-only 写尾；后台线程按逻辑序号 `cut_seq` 增量封存新写入为只读冻结段（仅处理新增增量，将后台构建工作量降低 16×，如 96,770 → 5,888 条），彻底消除整窗重建与双写切换漏洞。
  3. **Epoch-Based Reclamation (EBR) 替代热路径 `shared_ptr` 原子计数**：消除高并发查询与多播时原子引用计数带来的 Cache-line bouncing，结合**双流完成水位线（Completed Watermark）**实现有界乱序下的安全 $O(1)$ 整段过期回收与形式化 `drain` 完成屏障。
  4. **理论建模（加分项）**：建立写尾锁竞争与多核扩展的排队论/Amdahl 解析模型，定量推导从“共享写尾”切换到“NUMA-Local 分片写尾”的临界核数 $P^*$ 与到达率 $\lambda^*$。

#### 创新点二：面向不可变冻结段的“列式布局（PDX）+ 双模误差有界量化 + 代价自适应”SIMD 协同剪枝引擎（解决高维计算与内存带宽墙）
- **针对痛点**：在解决锁瓶颈后，89% 的耗时集中在高维候选距离计算；传统 IVF 全探测无效、有限探测召回骤降，现有水平布局（AoS）标量量化在低阈值（0.90）下失效且未利用 SIMD 硬件能力。
- **核心技术创新**：
  1. **冻结段内 PDX 风格列式分块布局（Blocked Dimension-Major Layout）**：在后台封存冻结段时，将段内每 64/128 条高维向量转置为列式内存块（同一维度连续存放），配合微批查询（如 16–64 条 Query 一起扫描同一冻结段），将内存访问从随机指针追逐变为顺序缓存流，大幅提升 L1/L2 命中率与 SIMD 通道利用率。
  2. **双模误差有界剪枝机制（Exact / Bounded-ANN Dual-Mode）**：
     - **精确模式（100% Recall）**：在列式块上结合**紧凑整数下界（SQ8/SQ4 保守下界）+ 维度分组提前退出（Early-Exit Distance Kernel）+ 残差精确复核**，在严格零假阴性下剪除 85%–95% 候选；
     - **有界近似模式（目标 Recall ≥ 99% / 95%）**：引入 **RaBitQ（随机正交旋转 + 1~4 bit FastScan 位运算下界）或 ADSampling 维度渐进采样**，利用冻结段不可变特性在后台一次性完成编码与旋转，在超大窗口（10万+ 向量）下实现 5–15× 吞吐跃升且具备严格理论误差界。
  3. **选择度感知的自适应剪枝门控（Selectivity-Aware Pruning Gate）**：针对 Codex 11-30 发现的“阈值降至 0.90 时量化过滤退化”问题，在线统计每段量化通过率 $p_{\text{pass}}$ 与复核代价，基于轻量代价模型 $C_{\text{quant}} + p_{\text{pass}} C_{\text{exact}} < C_{\text{early\_exit}}$ 动态决定开启量化过滤或直通 SIMD 批核，避免负优化。
  4. **跨架构 SIMD 微批距离核（ARM NEON/SDOT + x86 AVX2/AVX-512）**：补齐 `simd_distance.cpp` 的 ARM64 NEON/SVE 向量化与 $4\times 4$ 寄存器分块微批内核，并同步补齐 **Segment-HNSW 范围查询**作为完整并发图索引对照基线。

#### 创新点三：面向大规模多核/NUMA 与倾斜漂移流的“两级语义路由 + 零迁移版本化分裂”机制（打通 4 月草稿与大窗口高核扩展）
- **针对痛点**：当窗口扩大至 5 万–50 万条向量、核心数扩至 32–128 核（双路/四路 NUMA）时，所有核心全扫共享冻结段会撞击内存带宽墙和跨 NUMA 互联瓶颈；而传统静态质心分区在 Zipf 倾斜或语义漂移下会发生严重负载失衡，同步迁移状态又会阻塞热路径。
- **核心技术创新**：
  1. **NUMA 亲和的两级语义分区与粗细解耦**：粗粒度质心层（$K_c \approx 4P$）按 NUMA 节点与 Worker 映射，仅在**窗口规模超过带宽阈值时自动启用**；Worker 内部对各自管辖区域维护独立的列式量化冻结段（细粒度剪枝），实现路由粒度与本地剪枝解耦。
  2. **负载感知幂均值预算路由（Load-Aware Budgeted Multicast）**：基于 EWMA 区域热度 $\rho(c)$ 动态调整边界多播预算 $\text{budget}(c) = \text{clamp}(B_{\text{base}}/\sqrt{\rho(c)}, 1, B_{\text{max}})$，配合 Power-of-Two-Choices 打破边界平局，解决 Zipf(1.5) 偏斜下的长尾延迟与副本爆炸，同时用共享模型（`CentroidPartitionerModel` + RCU）消除冷启动多实例路由不一致。
  3. **利用滑动窗口有限生命周期的“零迁移”版本化在线分裂（Zero-Migration Versioned Split）**：热点质心触发后台 2-means 轻量分裂后，通过安全 EBR/RCU 原子切换路由表版本；**历史数据保留在原分区冻结段中随完成水位线自然过期，完全无需昂贵的状态迁移**，在 1 个窗口周期 $W$ 内平滑完成重平衡（过渡期通过双版本冻结段只读视图保召回，避免过渡期召回断崖）。

#### 创新点四：低开销微批执行平面与面向流式 AI 的有界快照契约集成（打通系统端到端闭环，适合作为系统实现与应用章）
- **针对痛点**：Codex 实测显示，1.6s 窗口下同步结果收集器占 `apply` 24%，Dense 场景下 Python 结果物化耗时是 C++ 引擎的 17 倍，且 `StreamEnvironment` 通用流图缺少完成水位线传播。
- **核心技术创新**：
  1. **通用流图水位线传播 + 每 Worker 批收集无锁环形输出队列**：消除热路径 `sink_collect` 锁竞争与逐条 emit 虚函数开销。
  2. **基于 Python Buffer Protocol / Arrow 列式批交接的零拷贝绑定**：一次将整批 `(left_uid[], right_uid[], ts[], sim[])` 以连续 NumPy/Arrow 视图暴露给 SAGE 与下游应用，消除逐对象分配与 GIL 争用。
  3. **确定性版本绑定语义快照契约（Version-Pinned Bounded Snapshot Contract）**：将 Runtime 的 `generation_id / cut_seq / watermark` 显式绑定进输出契约，在真实 NVD 安全情报流与 GitHub PR 日报聚合（`auto-research-report`）两个真实流式 AI 场景中验证端到端吞吐、延迟与可追溯性。

---

### 5.3 建议研究生大论文完整章节结构

| 章节 | 标题建议 | 核心内容与对应创新点 |
|---|---|---|
| **第 1 章** | 绪论 | 实时大模型/流式 RAG 背景、滑动窗口向量相似性连接形式化定义、多核并发四大张力（锁竞争、高维带宽墙、倾斜漂移、跨层开销）、论文主要贡献与组织结构 |
| **第 2 章** | 相关工作与问题分析 | 多核流连接系统（Handshake/PIM-Tree/ScaleJoin/BriskStream）、动态向量索引（SPFresh/FreshDiskANN/Quake/LSM-Vec）、高维剪枝布局（ADSampling/RaBitQ/PDX）；**现有原型深度剖析实验（引用 Codex 审计的真实 breakdown 数据作为 Motivation！）** |
| **第 3 章** | 确定性锁外并发状态与增量冻结生命周期协议 | **创新点 1**：序号归属单次发射理论证明、Write-Tail + Sequence-Sealed Segments、EBR 安全回收、完成水位线乱序过期与形式化 `drain`、共享写尾 vs 分片写尾临界排队模型 |
| **第 4 章** | 面向冻结段的列式布局与代价自适应 SIMD 剪枝引擎 | **创新点 2**：PDX 列式冻结段布局、Exact(SQ+EarlyExit) / Bounded-ANN(RaBitQ/ADSampling) 双模剪枝算法与误差界分析、选择度自适应门控、ARM NEON / x86 AVX2-512 微批核设计 |
| **第 5 章** | 面向大窗口与倾斜漂移流的 NUMA 感知两级语义路由 | **创新点 3**：共享质心模型 RCU、两级粗细解耦路由、负载感知幂均值预算分配、滑动窗口免迁移版本化在线分裂与过渡期召回边界分析 |
| **第 6 章** | BriskFlow 引擎实现与流式 AI 中间件集成 | **创新点 4**：C++20 引擎架构、水位线流图、无锁批收集器、零拷贝 pybind11/Arrow 绑定、SAGE + BriskSnapshot 契约与多场景端到端落地 |
| **第 7 章** | 实验评估与深度分析 | 7 大实验矩阵（正确性与确定性、端到端基线对比、多核与 NUMA 扩展性、大窗口与选择度敏感性、倾斜与漂移压力、逐组件消融与 `perf` 微架构剖析、端到端 AI 应用验证 + 显式退化边界） |
| **第 8 章** | 总结与展望 | 全文工作总结、局限性（异构 GPU/NPU 卸载、分布式跨节点扩展、多模态融合连接）与未来研究方向 |

---

## 六、大论文必须补充的 7 组完整实验矩阵

> [!TIP]
> 研究生大论文评阅最看重**“公平基线、严格真值校验、多维敏感性、硬件微架构归因、负向边界诚实报告”**。Codex 阶段已经建立了极佳的工程规范（Float64 Oracle 逐对 SHA256 校验、ASan/UBSan/TSan、固定种子打乱顺序重复测量、单线程 BLAS 隔离），大论文应在此高标准上扩充至以下 7 组实验：

### 6.1 实验数据集与硬件平台矩阵（打破“仅 3K 单一镜像数据集”局限）

| 数据集 | 维度 $d$ | 规模 | 特征与验证目标 |
|---|---:|---:|---|
| **NVD 2024-Q1 + CISA/Vendor（BGE-small）** | 384 | 3K–50K | 真实安全情报文本嵌入，**真实异源双流**（左流 NVD，右流 CISA/Advisory/PR），贴合 LLM 中间件场景 |
| **SIFT-1M** | 128 | 100K–1M | 经典 ANN 基准，低中维、高吞吐压力，验证多核写锁与分片临界点 |
| **Cohere / Wikipedia-BGE / OpenAI-Emb** | 768 / 1536 | 100K–500K | 真实高维 LLM 语义向量，检验 PDX + RaBitQ 在高维内存带宽受限下的剪枝收益 |
| **GIST-1M** | 960 | 100K | 经典高维难剪枝分布，测试三角不等式/量化剪枝的鲁棒性 |
| **Synthetic Controlled Traces** | 128 / 384 / 768 | 100K–1M | 可控参数压测：**Uniform / Zipf(1.0) / Zipf(1.5) / Zipf(2.0)** 倾斜流、**Abrupt/Gradual Semantic Drift** 漂移流、**Bounded Out-of-Order** 乱序流 |

**建议测试硬件平台**（最好做到**跨架构双平台验证**，极大增强系统大论文含金量）：
1. **ARM64 多 NUMA 服务器**：现有 Coder Kunpeng-920（扩展申请/实测至 32–64 核，跨 2/4 NUMA Node，测 NEON/SDOT 加速与 NUMA 亲和性）。
2. **x86-64 多核服务器**（如有实验室机器）：支持 AVX2 / AVX-512，验证 SIMD 跨架构通用性。

### 6.2 七组核心实验设计清单

| 实验组 | 实验名称 | 对比基线 / 变量 | 核心观测指标 | 要证明的科学结论 |
|---|---|---|---|---|
| **Exp-1** | **正确性、确定性与并发安全验收** | Exact Mode vs Float64 Oracle；乱序延迟 $L \in \{0, 100, 500, 2000\}\text{ms}$；持续后台冻结/分裂/关闭压力 | TP/FP/FN、Recall=100%、Precision=100%、零重复、ASan/UBSan/TSan 零报错 | 证明序号归属协议、EBR、完成水位线在任意核数和乱序下均无漏对/重对/数据竞争 |
| **Exp-2** | **全基线端到端性能与质量帕累托前沿（Throughput vs Recall）** | Legacy Shared-BF(QIQ)、Optimized Shared-BF(Lock-out)、Shared-IVF(nprobe sweep)、Clustered-Join、HNSW-Range、S3J、LSH(Danny)、HDR-Tree、**VSJoin-Exact**、**VSJoin-RaBitQ(99%/95%)** | 吞吐（records/s）、**有效吞吐**（Throughput × Recall）、p50/p95/p99 尾延迟、Recall-Latency Pareto 曲线 | 在 100% 精确点显著领先全部精确基线；在 95%–99.5% 近似点全面支配 IVF/HNSW/Clustered/S3J |
| **Exp-3** | **多核强扩展性与 NUMA 临界相变实验** | 并行度 $P \in \{1, 2, 4, 8, 16, 32, 64\}$；对比共享写尾 vs 分片写尾 vs NUMA 亲和两级路由；小窗口(1K) vs 大窗口(50K/200K) | Speedup 曲线、并行效率、锁获取/持有 breakdown、跨 NUMA 访存率（`perf`） | **正面回答 11-30 遗留问题**：画清“共享写尾 vs 分片/两级路由”的精确性能相变边界，证明在高核/大窗口/多 NUMA 下两级路由的不可替代性 |
| **Exp-4** | **高维布局、量化与选择度自适应门控实验** | 阈值 $\theta$（覆盖选择率 $0.01\% \sim 50\%$）、维度 $d \in \{128, 384, 768, 1536\}$、窗口大小 $W$；对比 AoS 标量 vs Early-Exit vs SQ-AoS vs **PDX+SQ** vs **PDX+RaBitQ+SIMD** vs **带自适应门控** | 墙钟耗时、精确验证次数削减比、构建 CPU 占比、吞吐随选择率变化曲线 | 证明 PDX+SIMD+RaBitQ 将剪枝收益推升至 4–10×，且自适应门控在低阈值（0.90/0.50）完全消除退化 |
| **Exp-5** | **倾斜分布与语义漂移鲁棒性实验** | Zipf($\alpha \in \{0, 1.0, 1.5, 2.0\}$)；30s–300s 周期语义中心突变/渐变漂移；对比静态分区 vs 固定多播 vs 全量迁移分裂 vs **负载感知预算 + 零迁移版本分裂** | Worker 负载不均衡度（max/mean）、漂移恢复时间、过渡期瞬时 Recall 波动、控制面 CPU 占比（目标 <2%）、长时稳态 RSS 内存曲线 | 实证 4 月论文草稿的 P2/P3，同时用真实时间序列曲线验证长时间运行无内存泄漏（RSS 平稳有界） |
| **Exp-6** | **逐机制消融与微架构深度剖析（`perf` + Breakdown）** | 逐项开关：① 锁外不可变块 ② EBR 去原子计数 ③ PDX 列式布局 ④ NEON/AVX 微批 SIMD ⑤ SQ/RaBitQ 剪枝 ⑥ 两级路由+预算 ⑦ 无锁 Batch Collector | 各阶段时间 Breakdown（写/快照/剪枝/复核/发射/构建）、**IPC、L1/L2/L3 Cache Miss Rate、DRAM 带宽利用率、分支预测失败率、futex 等待次数** | 把每一个百分比的加速严格归因到算法剪枝、缓存局部性、SIMD 吞吐或同步开销消除 |
| **Exp-7** | **端到端流式 AI 中间件闭环验证（SAGE + BriskFlow）** | ① NVD 漏洞情报流（BriskSnapshot）；② GitHub PR 语义聚合（`auto-research-report`）；对比逐条 pybind11 vs **Arrow 零拷贝批绑定**；对比纯静态 RAG 重建 vs 常驻语义窗口 | 端到端吞吐与 p99 延迟、Python 边界耗时占比（目标从 17× 压降至 <10%）、窗口新鲜度延迟、下游 LLM 证据覆盖率与幻觉/可追溯指标 | 体现系统的真实应用价值，将内核加速真正转化为上层流式 AI 应用的端到端收益 |

> [!WARNING]
> **必须保留“负向结果与退化边界（Degradation Boundaries）”专节**：
> 延续 BriskFlow 团队严谨的实证风格，明确报告并量化系统在极端条件下的边界表现，例如：
> - 极低阈值/全连接退化区（选择率 >30% 时计算转为输出/物化受限，展示自适应门控的兜底效果）；
> - 极快漂移区（漂移周期短于窗口 $W$ 且超过分裂检测窗口时的瞬时延迟抬升）；
> - 超大批次微批（Batch > 1024）导致的 p99 尾延迟拐点。

---

## 七、分阶段工程落地与论文推进路线图（建议 12–16 周）

| 阶段 | 周期 | 工程开发任务（基于 `codex/vsjoin-sealed-ranges` 分支演进） | 里程碑产出（直接对应论文章节） |
|---|---|---|---|
| **Phase 1：微架构加速与列式冻结段** | 第 1–3 周 | 1. 在 `simd_distance.cpp` 补齐 ARM64 NEON/SDOT（及 x86 AVX2/512）微批距离核；<br>2. 将 `sealed-ranges` 冻结段重构为 PDX 列式分块（64 向量/块）+ 自适应选择度门控；<br>3. 引入 RaBitQ/4-bit FastScan 双模下界，补齐 HNSW 范围查询基线。 | 完成第 4 章核心算法与代码；跑通 Exp-4 与 Exp-6 的 SIMD/缓存微架构剖析（`perf stat`）。 |
| **Phase 2：高核/NUMA 扩展与 EBR 生命周期** | 第 4–6 周 | 1. 用轻量 EBR 替换热路径 `shared_ptr` 原子计数；<br>2. 实现 NUMA 感知线程绑定与本地内存分配；<br>3. 落地两级语义路由（共享 `CentroidPartitionerModel` + 负载感知预算 + 零迁移版本分裂），构造 10 万级大窗口与 P=1..64 压测，定位共享写尾 vs 两级路由的相变点。 | 完成第 3、5 章理论与代码；跑通 Exp-1、Exp-2、Exp-3、Exp-5，填满原 4 月草稿的所有真实图表。 |
| **Phase 3：端到端零拷贝与流图闭环** | 第 7–9 周 | 1. 通用 `StreamEnvironment` 补齐完成水位线传递；<br>2. 实现每 Worker 批收集无锁环队列，消除 `sink_collect` 热点；<br>3. `bindings.cpp` 新增批量 NumPy/Arrow 零拷贝输出接口，接入 SAGE/BriskSnapshot 与真实异源双流回放。 | 完成第 6 章实现与 Exp-7 端到端实验；将 Dense Python 物化开销压降一个数量级。 |
| **Phase 4：长时稳态压测与大论文撰写** | 第 10–14 周 | 1. 全矩阵 5 次重复实验（含长时 RSS 曲线与退化边界）；<br>2. 统一图表风格与数据可复现证据包；<br>3. 撰写并打磨研究生大论文全文与答辩 PPT。 | 形成完全自洽、数据真实可复现的硕士/博士大论文终稿及可开源复现 Artifact。 |
