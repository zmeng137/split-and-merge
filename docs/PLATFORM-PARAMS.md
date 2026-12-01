# SAM 参数 JSON 接口

悬铃木前端可通过 `execution.regroup_mode` 选择 `parallel`（默认）或
`serial_incremental_qr`。运行中QR/SVD进度的结构化接口及完整示例见
[前端模式与进度 JSON](FRONTEND-JSON.md)。

悬铃木和 Torus 统一使用 `sam-submit --cluster 集群名 --params 文件`，先从科学 JSON 生成平台无关的计划，再由后台匹配资源、数学库和调度器。用户只选集群；安装与资源差异见[后台配置](CLUSTERS.md)。详见[任务规划与平台资源匹配](SUBMISSION-FLOW.md)。下文历史交付说明不代表此流程改动已经部署。

2026-09-28 冻结补充：JSON 线路来源新增独立 `qasm`，并接入已有 `qsim/qsim_package`；详见 [线路文件契约](CIRCUIT-FILE-INPUTS.md)。connected 查询见 [测量扩展](CONNECTED-CORRELATORS.md)。本轮已纳入 [源码冻结](FREEZE.md)，包含 C++ 改动，需要重新编译；尚未部署。下文关于“4 个 Python 文件”的描述仅对应此前 params 适配交付。

QASM 的后台接入字段、编号映射、Schema、成功回执和错误边界已单列为 [QASM 接入契约](QASM-CONTRACT.md)。

这是一层 Python 输入适配，源码由 `common/` 和对应的 `circuit/`、`measurement/` 专用文件组成，选定来源见根目录 `CURRENT.json`。先按 [构建说明](../README.md#源码与构建) 组合完整源码，再使用下述源码相对路径。此次没有改变资源规划、进程网格、MPS/SVD 内核或测量内核。新增接口需要重新封装、安装后才在服务器生效。

## 调用方式

悬铃木线路的横向/竖向分块由 `partition_program.unit` 选择，行数或列数由 `candidate_layouts[].group_sizes` 设置。两种方向复用同一计算流程；Torus 参数不变。完整说明与示例见[悬铃木分块](SYCAMORE-PARTITIONS.md)。

新统一前端的用法如下；原灵晟后台仍保留 `sam-submit job.json` 兼容入口：

```bash
sam-submit --cluster compute-a --params params.json
```

对应源码入口是 `tools/sam_auto/__main__.py`。输入的 `schema` 直接选择计算类型：`sam.job.v2` 保留原线路契约；`sam.swap_ising.v1` 选择周期二维 Ising，完整字段见 [周期 Ising](TORUS-ISING.md)。不增加网络选择字段或嵌套包装。`--params` 与位置参数不能同时传；`--report`、`--run`、`--submit-attempt` 不能同时接收新的任务输入。原有 `--prepare-only`、`--record` 保持可用。

独立测量使用新的提交入口（安装时可命名为 `sam-measure-submit`）：

```bash
python3 -B /已部署的测量包/tools/sam_measure_bench/submit.py --params params.json
```

它依次调用现有 `campaign.prepare`、`campaign.submit`，不让平台再外包一层 Donau 作业。`--prepare-only` 只准备，不提交；准备阶段仍会检查已有二进制、检查点、资源预算并查询/等待合格节点。随后可以使用原来的 `campaign.py submit --state ...` 提交该已准备记录。

## 独立测量的完整 JSON

```json
{
  "schema": "sam.measurement.job.v1",
  "source_attempt": "/home/share/fangtianyao/REPLACE-completed-circuit-attempt",
  "deployment": {
    "state": "/home/share/fangtianyao/REPLACE-new-measurement-state",
    "legacy_package": "/home/share/fangtianyao/REPLACE-verified-helper-package",
    "queue": "q_hpcapp",
    "account": "common",
    "min_available_gib": 420,
    "memory_poll_seconds": 60
  },
  "request": {
    "schema": "sam.saved_mps_benchmark.request.v1",
    "site_ids": [0, 1],
    "shots": 10000,
    "seed": 1234,
    "repeats": 1,
    "modes": ["parallel"],
    "batch_size": 0,
    "result_storage": "shared-rank0",
    "queries": [
      {"kind": "expectation", "operators": [], "label": "NORM"},
      {"kind": "expectation", "operators": [[0, "Sz"]]},
      {"kind": "expectation", "operators": [[1, "Sy"], [0, "Sx"]], "label": "Sx(0)Sy(1)"}
    ]
  }
}
```

上例是格式示例，需要替换路径并匹配真实的两站点 MPS；交付示例另提供与已有最小线路对应的九站点版本。用户选择的 MPS 由后台解析为 `source_attempt`；它必须有原流程认可的最终检查点 `checkpoints/FINAL.native` 或 `FINAL.samdpc2`（恰好一种）及 `verified-resources.json`。JSON 包含全部测量输入；MPS 是被引用的数据文件，不内嵌在 JSON 中。

`deployment` 和服务器路径由可信后台填写，不直接开放给网页用户。后台继续负责账号权限、允许访问的 MPS 和工作目录范围。以下键完整列出本适配层新增的外层契约；未知键报错，不静默忽略。

| 外层字段 | 类型 / 默认 | 作用 |
|---|---|---|
| schema | 必填 `sam.measurement.job.v1` | 提交请求版本 |
| source_attempt | 必填绝对路径 | 已完成线路的来源记录；只读 |
| request | 必填对象 | 下面的原生测量请求 |
| deployment.state | 必填绝对路径 | 新测量记录；已存在时报错，不覆盖，也不自动重投 |
| deployment.legacy_package | 必填绝对路径 | 已验证的启动依赖包；必须符合现有 helper 一致性校验 |
| deployment.queue | 必填字符串 | 当前 Donau 队列，沿用原队列名规则；不是固定某个队列 |
| deployment.account | 字符串，`common` | 调度账号 |
| deployment.job_name | 字符串，`sam-measure-bench` | 1～64 位字母/数字/下划线/连字符，以字母或数字开头 |
| deployment.resource_plan | 绝对路径或 null，默认 null | 默认使用来源的 `verified-resources.json`；指定值仍须通过原资源与内存准入 |
| deployment.integrity_index | 绝对路径或 null，默认 null | 仅旧 SAMDPC2；SAMNCP1 必须为 null |
| deployment.min_available_gib | 正整数，420 | 动态筛选内存下限；不改原估算与运行时校验 |
| deployment.memory_wait_seconds | 非负整数或 null，默认 null | null 持续等待；0 单次筛选；正数为等待期限 |
| deployment.memory_poll_seconds | 整数 30～3600，60 | 原节点查询周期 |
| deployment.exclude_nodes | 字符串，空 | 原显式节点排除列表；默认不指定排除，动态选节点 |
| deployment.expected_sites | 正整数或 null，默认 null | 可选来源站点数断言，最多 1000000 |
| deployment.expected_layers | 非负整数或 null，默认 null | 可选来源已完成层数断言 |

`request` 只接受：`schema/site_ids/queries/shots/seed/repeats/modes/batch_size/result_storage`。继续使用已有测量内核契约，适配层补以下生产默认值：`repeats=1`、`modes=["parallel"]`、`batch_size=0`、`result_storage="shared-rank0"`。`shots>0` 时必须指定 uint64 `seed`；`shots=0` 时未给种子补 0。shots 上限 1000000，repeats 为 1～4，query 数量为 1～1000000。site_ids 必须严格升序、无重复，并恰好等于实际 MPS 的全部站点 ID，不能只列被测站点。

第一个 query 必须是空算符的 NORM；后续支持 0～2 个 Sx/Sy/Sz 算符的期望值或与 site_ids 等长的二进制振幅查询。算符数组是原生的应用顺序，不能排序；同站点混合分量尤其要保持顺序。重复 query 也保留。标签仅是文字，不驱动计算。`query_preset`、`observable_values` 等旧生成器统计不是这个公共 JSON 的输入，不能连同旧 profiler 请求原封不动塞进来；应选取上述执行字段。

JSON 读取上限 16 MiB，支持 UTF-8 / UTF-8 BOM，拒绝重复键、NaN/Inf、溢出浮点、布尔冒充整数、非法算符与位串。来源站点对照、内存预算和动态选节点仍走原 prepare 链。实际输出 `state/request.json` 和读取时的原始 `state/params.json` 字节一起进入 `campaign.json` 的哈希绑定；准备后修改它们会被现有 verify 拒绝。

## 回执、兼容和范围

- 测量成功提交后仍从 `state/submission.json` 读取 `job_id`；记录 `state` 以便调用原 `watch` / 收集工具。程序退出 0 表示准备成功或提交接受，**不是科学计算完成**。平台按已确认的异步 Donau 模式跟踪任务。
- 计算 `Attempt:` 和原回执规则保持不变；此次没有将旧计算回执改造成新的标准 job_id 接口。
- 旧测量 `campaign.py prepare ...` 的 presets 保持原样，内部二进制位置参数及顺序不变。JSON 的采样次数和种子进入现有内核，不经过另一个采样实现。
- 统一进度、SIGUSR1、平台工作目录生命周期、KML 目录映射与真实资源标定仍待目标平台验收。

## 部署边界

当前冻结源码包含文件解析器、线路编译接入、connected 查询规划和结果汇总，须重新编译、封装后部署。旧 v19.2/v27.3 二进制不会自动获得这些能力；本次只完成本地源码冻结，未进行远端安装或作业提交。以下两段记录的是此前纯 Python `--params` 适配的来源。

本仓库包含当前源码；输入适配只涉及 **4 个 Python 文件**，部署需要重新封装并产生安装回执，不能直接覆盖运行包。选定源码来自 Git `360f82e`；对应的代码差异由 Git 保留，数值源与构建配置逐文件不变。简要来源和验证结论见 [验证记录](VALIDATION.md)。

现有安装会检查 `installation.json`、`measurement-package.json` 等身份记录。发布人员应在新目录按原安装/封装流程应用增量、生成新的清单与安装回执；不能直接覆盖旧冻结目录、删除校验或把旧哈希继续当新包使用。正在运行/已准备的旧任务继续引用旧包。纯 Python 适配本身不要求重编 SVD 或测量内核。

本地验证覆盖输入、原调用兼容、模拟 HPC 边界的真实准备/哈希/回执链；未部署到集群、未在 Donau 运行。完整新安装包和目标环境最小算例仍需平台部署验收。

## 请求大小与示例

输入参数 JSON 上限为 16 MiB。完整测量请求还会按实际写出格式，在创建状态目录及查询节点之前检查计算内核的元数据上限 `max(1 MiB, rank_memory_ceiling / 64)`（整数除法）。超限需减少请求大小，不能绕过内存检查。

接口示例：[线路](params/circuit.json)、[QASM 线路](params/qasm.json)、[独立测量](params/measurement.json)。connected 两点期望查询在原 query 对象内增加布尔 `connected: true`，省略则保留原行为；具体限制与结果字段见 [connected 契约](CONNECTED-CORRELATORS.md)。验证边界和选定来源见 [验证记录](VALIDATION.md)。


## 周期 Ising 的统一提交

`sam-submit --cluster compute-a --params ising.json --prepare-only` 选择当前 swap 和直接测量路径。科学 JSON 不注入线路的 execution/measurement 字段；资源由科学计划及站点部署配置推导。完整输入和输出见[周期 Ising](TORUS-ISING.md)，准备/提交/执行边界见[提交流程](SUBMISSION-FLOW.md)。旧 ring/async/MC 输入和旧 Torus 命令已移除；旧已准备任务继续使用原安装。
