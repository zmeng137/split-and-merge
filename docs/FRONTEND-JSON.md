# 前端 JSON：执行模式与运行中进度

科学输入继续使用 `sam.job.v2`。前端下拉框把“并行版”写为
`execution.regroup_mode="parallel"`，把“串行版”写为
`execution.regroup_mode="serial_incremental_qr"`。未填写时保持并行。
这是执行链选择，MPI/线程/节点仍由后台资源规划，不让浏览器自行填写。

```json
{
  "execution": {
    "regroup_mode": "serial_incremental_qr",
    "retention": {"kind": "bond-dimension", "maximum_bond_dimension": 256},
    "performance_profile": {"enabled": true}
  }
}
```

上面是完整线路 JSON 中的 execution 字段。可提交的完整样例见
[并行](params/circuit.json)与[串行](params/circuit-serial.json)。
提交器保留性能记录和各路径已有的动画进度输出。可选 `performance_profile.interval_capacity`
控制每进程记录容量，默认 200 万条；该值在规划时冻结，运行时不得临时扩大。
后台统一 CLI 及覆盖规则见 [PROFILING.md](PROFILING.md)。
串行模式只支持 product 初态与固定 bond dimension；若使用 experiment 来源，
需明确设 `experiment.numerics.trunc_tol=0`，由其 chi_max 生成固定秩策略。
非零容差不会被静默忽略。Torus `sam.swap_ising.v1` 继续使用现有 swap 方法，
不接受悬铃木的这两个执行模式字段。

前端可在准备任务前读取选项与默认值，无须连接调度器：

```sh
sam-submit --capabilities
```

响应 `sam.frontend_capabilities.v1` 提供 `mode_field/default_mode/modes`，
各选项带 `value/label`。实际输入仍由原生科学规划和资源匹配检查。
`animation.scope="block_operations"`、`animation.gate_list_required=false`
说明下述块级动画不以完整门列表为前提。

## Torus 路由选择

Torus 使用 `sam.swap_ising.v1`，其模式选择与上面的线路执行模式分开。
前端增加“用户分组 / 自由路由”选择，按下面的规则生成科学输入即可：

| 前端选择 | 发送的科学字段 |
|---|---|
| 用户分组 | 保留原来的两个 `partitions`，省略 `routing` |
| 自由路由 | 省略 `partitions`，发送 `"routing": {"mode": "auto_pairs"}` |

不要把未使用的分组发送为空数组或 `null`；两个字段同时存在仍是错误。
模型、初态、时间步和数值参数沿用原契约，行列均至少为 3。
前端不用生成内部分组，也不用指定 N/R/T、进程网格、tile 或存储布局。
普通自由路由不添加 `extraction`，这属于单独的 CAMPS 实验功能。
上述 `--capabilities` 的既有 `modes` 描述线路执行模式，不能直接当成 Torus 路由选项。
完整输入、输出及准入边界见 [Torus 契约](TORUS-ISING.md)。

## 块级动画的最小输入

P/Q 分块、QR/LQ、SVD、合并、重分布和“该块正在作用线路”的动画，
**不要求 gate list**，不能因准备阶段没有 `resolved_circuit.json` 而阻塞。
准备阶段提供已核实的 site ID/坐标/拓扑、分块的有序 site 集合与 site_order，
以及 scientific-plan 的 compiled_schedule；运行阶段使用下述真实事件及层完成记录。
临时块映射由计划和事件中已知的 site_ids 提供；缺失时只显示阶段，不能由矩阵尺寸猜分块。
并行块可以各自完成，不要等所有 rank 都结束才更新画面。

逐个物理门的名称、参数、控制/目标位和精确门高亮是可选增强，才需要
resolved circuit 及执行映射。一次 apply 可能批量执行多个融合门，site_ids
也可能表示整个块，不能冒充一个门的开始/结束。SAM 的 science-plan.operations
是资源形状清单，不是完整执行时间线；现有门列表仍在最终 stage6 结果中发布。
如读取该结果，resolved_circuit 的单比特/双比特子层不能直接当执行层；应通过
lowering_receipt 的 transport_layer_index 对齐动态计划的 compiled_schedule.layers[].layer_ordinal。

Torus 使用 sam.swap_program.v1 中的 operations 和 before/after 布局，配合
operations.jsonl 的 ordinal；无需增加 Circuit 门列表。Torus 列重排是表示调整，
不能画成额外物理 SWAP 门。普通用户下载文件见 [RESULT-FILES.md](RESULT-FILES.md)。

## 进度 JSON

对已有 attempt 使用统一集群入口；此操作不提交或重跑作业：

```sh
sam-submit --cluster compute-a --progress /absolute/attempt
sam-submit --cluster compute-a --progress /absolute/attempt --cursor cursor.json
sam-submit --cluster compute-a --progress /absolute/attempt --cursor cursor.json --rank-offset 256
```

响应是单个 `sam.frontend_progress.v1` JSON 对象。浏览器后台可直接把它作为
HTTP 响应体；若使用 SSE/WebSocket，则按 `events` 逐条推送，并保存返回的
`cursor` 对象作为下一次请求游标。Python 后台可直接调用
`sam_submit.progress.snapshot(attempt, cursor)`。本仓库提供 JSON 适配与 CLI，
不创建网站服务或公开监听端口；服务端须先按用户权限选择可信 attempt 路径。

| 字段 | 含义 |
|---|---|
| identity | attempt ID、路径绑定摘要和已知的调度 job ID；游标不能混用 |
| regroup_mode | 该任务实际提交的 parallel 或 serial_incremental_qr |
| current | 代表 rank 最后观察到的活跃分解或操作；未观察到时为 null |
| ranks | 每个被读取 rank 的最后事件、文件年龄和是否来自旧采样日志 |
| events | 本次游标后的开始/结束/失败事件，按 rank 分组、组内有序 |
| cursor | 下次查询使用的完整游标对象，不是整个响应 |
| rank_page | 本页偏移、rank总数及next_offset；较大作业按next_offset读取后续页 |
| completed_layer | 最后一个完整 layer scalar；缺失不代表第0层 |
| observed_status / result_receipt | 原后台状态和结果回执；不替代科学验收 |
| incomplete_history | 有界日志尾或rank上限导致历史不完整，应重新同步 |
| phase_percent | 始终为 null，底层没有 QR/SVD 内部迭代百分比 |

每个 `sam.frontend_event.v1` 包含 `rank/sequence/monotonic_ns`、`operation`
和 `phase`。`operation` 含 rank 内唯一 instance、kind、layer、局部 ordinal、
block、输入/输出矩阵形状、MPI组、线程与存储网格；中心 QR/LQ 还含
`center_from/center_to`。SVD核心实际尺寸、网格和rank数在可用时另给
`actual_core_*`，不能把 storage_grid 当成转置后QR或核心SVD计算网格。
`phase.kind` 为 qr / svd / back_transform / operation，`detail` 保留具体阶段名，
`status` 为 running / completed / failed。纳秒时间和序列号使用十进制字符串，
避免 JavaScript 53位整数截断。
`active_factor_stages` 保存粗粒度嵌套栈状态；内部QR步骤结束时，外层QR/LQ
仍活跃则继续显示外层阶段。center_from/center_to是从0开始的块索引。

新增的 `operation.layer_ordinal` 才是串行/并行统一的、从0开始的 Circuit 执行层：
它对应动态计划的 compiled_schedule.layers[].layer_ordinal，该层完成后 completed_layer_count 等于
layer_ordinal+1。该字段在公共执行层边界捕获，嵌套操作保留同一层号。
旧固定分块计划的 compiled_schedule 是分区对象，不含该 layers 数组。
旧 `operation.layer` 原值保持兼容，不作统一解读。初始化、独立测量、Torus
及无法确定层号的旧记录返回 null；旧原始事件也可能没有该字段。适配器不根据
模式、原始 layer 或 gate ID 猜测层号，不能将 null 当成第0层。
并非每层都会产生分解边界事件；例如串行路径可仅在换分块时报告 QR/SVD。
是否完成该层以 sam.layer_scalars.v1.completed_layer_count 为准，不能把缺少分解事件当成未执行。

x86 并行沿用同一契约。`phase.kind="operation"` 时，`operation.kind`
区分 split（分解整体）、merge（合并）、apply（本地门作用）、apply_panels
（分片作用及传输）、apply_worker_dispatch_join（worker 派发至原有 join）、
apply_cross_block_occurrence（跨块作用及提交）。后两类包含等待或提交协议，
不应标为纯计算时间；worker 内部不写事件，主线程在派发和 join 边界记录。
多个块可异步结束，不要等所有 rank 都结束后才更新已完成的块。

并行事件可包含 `operation.site_ids`（参与的物理 site ID）和 `source_block`；
临时块 ID 超出 JavaScript 安全整数范围时用十进制字符串，前端应视其为不透明 ID。
`phase.execution` 可选对象中的 `matrix_shape/process_grid/tile` 为二元数组，
`ranks/kernel` 为实际内核的进程数和名称；它优先于操作的存储网格。
小核心 SVD 只由真正执行的 rank 记录，显示为 1×1 网格、1 个进程。
粗粒度操作中未知的形状、线程或 owner 数保持 0，不能据此虚构执行资源。
split 的 `output_shape` 是返回的左因子形状；merge 的输入形状指左操作数，
输出形状指合并后的矩阵，具体语义由 `operation.detail` 补充。

适配器在有界的同 rank 事件历史中保留尚未结束的父操作；子步骤结束后仍能显示
split 或正在等待 join 的 worker。父开始事件已离开日志尾时，不猜测其状态。
这里 `current` 的累计时间只更新至该 rank 最新记录的时刻，不代表后台心跳。

## 采样、完成与部署边界

启动时启用 performance_profile，并将 `SAM_LIVE_PROBE_ROOT` 指向新建的
共享日志目录。统一 Donau 线路后台已有该路径，x86线路后台现在同步启用。
关键QR/SVD/回乘及上述并行操作边界写入各rank的 `.progress.jsonl` 并立即 flush；
原 `.live.jsonl` 继续保留30秒限频的详细诊断。读取旧安装时接口可回退到
`.live.jsonl`，此时 `sampled=true`，不能保证每个子阶段都有记录。

事件由实际数值调用入口/出口触发，长库调用期间的 running 表示“已进入、
尚未返回”；不伪造内部迭代百分比，也不把没有新事件判为卡死。
每rank每次最多返回64条事件，最多读取256个rank，每文件只读256KiB尾部。
超过rank页上限时按rank_page.next_offset查询其余rank；游标保留之前页面的进度。
超出可见历史会明确标记 incomplete_history。结束边界为rank-local，
不能当作全作业完成；不要跨节点比较或相减 monotonic_ns。
内核完成仅表示该调用及其包含的状态检查返回。小核心 SVD 之后仍有重分布和
调用方检查，必须保留外层 split 的最终失败状态，不能用子阶段成功替代整个操作验收。

operation.instance 是rank内唯一标识；原 ordinal 是对应种类的局部编号，
不是附件Torus program.json的连续全局编号。接入动画时应以
`identity + rank + operation.instance` 标记调用，并结合自身线路计划定位块和层。
统一 layer_ordinal 只用于 Circuit；原始 layer 不能直接当成Trotter轮次。附件的73个Torus操作不能
套到悬铃木任务上；完整全链布局动画仍由线路计划/拓扑适配，不从矩阵尺寸猜分组。

接口只读取日志和回执，不修改数值执行顺序、MPI同步或截断准则。
失败的日志写入仍记为诊断错误，不改变科学控制流。旧安装和已准备任务继续
使用其冻结程序；安装新版前须重新构建、资格验证并生成新的安装回执。
