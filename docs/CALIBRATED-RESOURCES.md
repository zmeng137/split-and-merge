# SAM 串行增量 QR 资源配置

入口是 `circuit/tools/sam_resources.py`。脚本只接受 `serial_incremental_qr`，生成配置和原生资源计划，不提交作业。无输入文件时默认串行；提供 job 时必须明确采用串行模式。并行 job 会在创建输出或调用原生程序前被拒绝，即使同时传入 `--mode serial` 也不会被转换。

```bash
python3 circuit/tools/sam_resources.py --chi 128
python3 circuit/tools/sam_resources.py --mode serial --core-dimension 8192
```

使用当前集群二进制生成完整计划时，先加载站点环境，然后提供原始 job 和 deployment：

```bash
source /home/share/zhoujingren/hpc_env.sh
python3 circuit/tools/sam_resources.py \
  --job input.json --deployment site.json \
  --sam-bin /path/to/serial-resource-build/sam.out \
  --output new-run
```

输出目录必须尚不存在。主要产物：

- `job.json`、`deployment.json`：独立输出和 checkpoint 路径，明确的核心配置。
- `science-plan.json`：先按科学算例计算矩阵上界，以 `max(min(m,n))` 判断 QR/LQ 后的 SVD 核心规模。
- `plan.json`、`resources.json`：原生规划器计算的整作业节点数、MPI 数和各 rank 峰值内存。
- `configuration.json`：完整测量来源、候选、适用范围和规划状态。
- `environment.sh`：站点环境加载后使用的线程、单 MPI SVD 后端和 KML HBM 配置。

单 MPI 指 SVD 核心。张量、QR/LQ、重排和通信仍可使用多个 MPI。参考算例的推荐配置为：

| 规模 | χ | 代表 SVD 核心 | SVD MPI × 线程 | 整作业节点 / MPI |
|---|---:|---:|---:|---:|
| 小 | 128 | 4096² | 1 × 16 | 4 / 32 |
| 中 | 256 | 8192² | 16 × 16 | 8 / 64 |
| 大 | 512 | 16384² | 32 × 16 | 16 / 128 |

这三档仅用于串行增量 QR。表中的整作业资源仅对应原 Sycamore53 电路、P=[5,2,5]、Q=[4,2,2,4]；其他输入由原生规划器重新计算。

## 选择规则及证据

按完整物理层 5 的 wall time 选择，前四层准备与末尾 closing record 不计入目标时间。每个候选只测一次；资源增加后提速达到 10% 才采用较大配置。此规则选择本轮候选中的近似配置。

三组串行资源比较直接复用原冻结版本的六次测量，每个候选一次。目录中明确标记为 `reused_historical_measurement`；它们不作为当前 PR head 的新计时。具体二进制哈希、作业号及两档候选保存在 `sam_resources_catalog.json`。

中间规模采用向上邻档；超过 χ512 或核心维度 16384 时，使用下述大 χ 候选搜索。`--allow-unmeasured` 保留为兼容参数，不再意味着固定回退到 32 MPI。

`PLANNED_AWAITING_ALLOCATION_ADMISSION` 只表示规划通过。计算前仍须按项目约定核对实际整节点独占 allocation、CPU/NUMA 绑定、通信、各节点可用内存及 scheduler/cgroup 限制，并在 qualification 后再次检查。

## 大于 χ512 的规划

大 χ 需要完整 job/deployment，脚本才会给出内存可行的估计配置：

```bash
source /home/share/zhoujingren/hpc_env.sh
python3 circuit/tools/sam_resources.py \
  --job input.json --deployment site.json --chi 2048 \
  --sam-bin /path/to/serial-resource-build/sam.out \
  --max-nodes 64 --output plan-chi2048
```

`--max-nodes` 只显式设置规划上限，不申请节点。省略时保留 deployment 中的上限，不会自动放宽。节点内存、每 rank 内存、工作区、安全余量全部保留。只给 `--chi 2048` 时输出 `CANDIDATES_REQUIRE_INPUT` 和候选清单，不能代替内存验收。

流程如下：

1. 原生 `science-plan` 给出当前电路、分块的矩阵上界，以 QR/LQ 后的核心尺寸确定搜索起点，不把 `32*chi` 当作任意输入的实际尺寸。
2. 枚举最多 12 个候选：若干二次幂 SVD 核心、每节点 8/16/32 MPI，线程采用已知大 χ 起点 16。小核心沿用小档，大核心逐档扩展，避免让每个小任务都占用最大的核心组。
3. 每个候选只运行 `plan` 和 `verify-plan`。按原生 rank/node 峰值、原节点上限和启动器统一 rank 额度排除不可行方案：预留节点内存 `max(16 GiB, 5%)`，峰值另留 2 GiB/rank。物理可用内存仍须在实际 allocation 后实测。
4. 仅在可行候选中，用历史 SVD 分项建立的估计分数排序；相对最省资源方案，分数改善达到 10% 才选择更大的配置。记录原生规划器实际使用的各档核心 MPI 数，包含其内存驱动的扩展。

历史 χ2048 记录提供 128/256 MPI 核心及 32 MPI/node 的候选种子。历史电路、分块和版本不同，记录只作为候选来源，不把历史层耗时当作当前版本预测值。证据摘要及原始文件哈希位于 `sam_large_history.json`。

大 χ 的 `svd_stage_score` 是 **SVD 阶段排序分数**，按当前科学计划逐次累加串行 SVD 的估计成本。大核心模型来自 χ512 的两档 SVD 分项，小核心使用 χ128 单 MPI SVD 分项。它没有预测 parent QR/LQ、GEMM、张量路由、初始化或最终输出的时间，不能解释为整层或整作业耗时。大 χ 推荐明确标记 `ESTIMATED_NOT_BENCHMARKED`。

主要产物仍为根目录的选中配置和资源计划，另有 `large-search.json` 和 `candidates/` 保存候选、拒绝原因、内存目标及估计模型。大 χ 使用原生按尺寸分档策略，因此单个作业可以有多种 SVD 核心 MPI 数；小核心可使用 `SAM_LOCAL_CORE_SVD=1`，分布式核心仍走 PZGESVD。

成功状态为 `PLANNED_ESTIMATE_AWAITING_ALLOCATION_ADMISSION`。若枚举候选在当前预算内均不可行，保存 `NO_FEASIBLE_CONFIGURATION`，不生成可执行的选中 `plan.json`；这只表示本次候选集合没有通过。应检查报告中的节点上限、分块、维度或内存限制，不能直接增加内存额度来绕过拒绝。候选密度和大 χ 性能仍需运行时 qualification/验收。

保留的串行参考输入只读验证示例：χ1024 在 32 节点上限内给出 32 节点、256 MPI、16 线程的估计方案，最大 SVD 核心为 64 MPI。χ2048 将规划上限显式设为 64 后为 56 节点/448 MPI、16 线程，最大 SVD 核心为 128 MPI。这些是当前分块和预算下的估计方案，不是新性能测量。χ4096 在本次所试候选中，即使规划上限为 128 节点仍没有方案通过；报告保留原生规划器拒绝原因，不据此认定其他分块或配置也不可行。

## 后端依赖与验证边界

串行小档使用 `SAM_LOCAL_CORE_SVD=1` 显式启用单 MPI LAPACK 后端：经内存账本约束的完整谱 ZGESDD，当前尺寸上限为 8192；多 MPI 核心继续使用 PZGESVD。默认不启用此选项。`fixed-core-v1` 固定子核心配置，周围 owner 的扩展和全部内存检查仍由原生规划器执行。这两项是串行资源脚本所需的后端支持。

本 PR 不包含固定 χ 数值零空间处理。并行版的 MPS 演化、截断和数值回执源码与当前 main 一致。串行规划仍会使用分布式 MPI 后端；这里的“串行”指增量 QR/逐次截断的算法模式。

保留的 8 项原生规划/拒绝路径记录来自此前版本，仅作串行规划依据；当前版本另验证配置规则、并行输入拒绝、源码清单和源码组装，完整构建以当前 head 的 Gitea Actions 为准。本次不新增科学作业或性能测量。
