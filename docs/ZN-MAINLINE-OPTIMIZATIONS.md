# 通用 ZN 主线优化

在已有 PR #37 的随机 SVD、分组中心移动和通信优化之上，本轮减少 rank 内串行工作、中间布局搬运及宽矩阵求解的额外工作，并按扇区预计完成时间分配 ranks。源码由 `source_tree.py` 原样组装；生产入口和测量负载沿用主线。

| 优化 | 执行方式与边界 |
| --- | --- |
| rank 内线程 | 输入范数和行缓存有限值扫描按固定区间分工；范数以 long double 累积，按固定顺序汇总。区间与线程数无关，小问题继续串行。相较旧串行求和可有舍入差异。grouped 路由只有明确标记不可变的读取与坐标映射并行；MPI、目的写入、资源准入及错误协调仍在调用线程。 |
| 扇区完成时间分配 | `SAM_ZN_SECTOR_BALANCE=completion` 在连续、互不重叠的 rank 组中选择分配，允许在节点内部划分边界。代价考虑实际形状、tile、初始候选宽度与幂迭代、通信及缓存；偏向压低最慢组代价。模型是几何估计，不预测实际秒数。节点拓扑来自实际共享内存域；每节点全体 rank 的账本上限之和须满足明确的节点数值预算。强制网格因子和每次分解的内存准入仍有效。默认 `legacy`。 |
| 保留合并布局 | `SAM_ZN_MERGE_CUT_HANDOFF=1` 允许已校验的 grouped 合并，直接把原生双块交给紧邻的切分或置换后切分；只接受相同步骤、位置及兼容的完整布局。保留操作与回调边界，按请求的顺序重切并保留外侧键与总电荷。门、测量、中心移动和导出不能跨过待消费的合并块。默认关闭。中心 QR/LQ 同时减少到目标本地布局的重复几何计算。 |
| 宽 SVD | `SAM_ZN_SVD_ORIENTATION=auto` 对宽矩阵准备只读的真实共轭转置 `Aᴴ`，沿原有显式扇区网格求解。重试及完整回退可复用准备结果；计算后还原原坐标 `U,Vᴴ`，用原矩阵验证边界和保留向量，残差取原方向和转置方向的保守上界。规划与运行按转置后形状核算，计入原、转置和输出因子的重叠生命周期；无法准入的可选行缓存退回分布式 GEMM。未设置时采用 `native`。 |
| 边界与有界重试 | `SAM_ZN_SVD_CUTOFF_MILLI=1` 时粗保护带和细证书共同使用距离上限 `1e-3`；未设置或 `0` 均为 `1e-5`。旧实现在该开关打开时仍对细证书使用 `1e-5`，所以这里显式放宽了细证书距离。保留残差、两侧 Gram、尾重、截断容差、硬键维数和概率预算仍适用。`SAM_ZN_SVD_BOUNDED_RETRY=1` 时同宽续做一次（幂迭代次数向上取整增加 50%），仍失败则在预算内向上取整扩宽 20% 重算一次，最后完整回退。没有使用跨切口学习的宽度预测。 |
| 单行 LQ 修复 | 对 `1×n`、`n>1` 的分布式 LQ，以及完整平衡 SVD 内同一形状的 LQ，复用镜像网格上的共轭转置 QR 路线。保留 collective 参数检查、工作区限制和账本计费。 |

选择完成时间策略时，设置 `SAM_ZN_SECTOR_GROUPS=auto`（或已有的合法显式组数）与 `SAM_ZN_SECTOR_NODE_MAX_BYTES`（启动准入留给数值数据的节点字节数，排除系统、运行时与其他预留）。每个 rank 仍需有限的总账本上限；新策略与 `SAM_ZN_SECTOR_NODE_RANKS` 互斥。按分配为每个 rank 设置实际可用核心和 OpenMP places，单设线程数量不保证线程分布在不同核心。观察 `sam.zn_completion_plan`、`sam.zn_completion_node`、`sam.zn_attempt_elapsed`、`sam.zn_batch_elapsed` 及操作记录中的 `merge_pair_retained`、`cut_from_retained_pair`，以确认实际生效路径。几何预估与账本峰值不能替代物理内存测量。路由细分计时嵌套在总计时内；库内部 MPI 未直接观测。

便携回归用 `python3 -B circuit/tools/sam_zn_validation/portable.py --jobs 4`。组装线路视图后，可在站点工具链上用 `make -f Makefile -f config/lingsheng.mk -f tools/sam_zn_validation/native-optimization-compatibility.mk -j4 native-optimization-compatibility` 编译七例回归入口；另有 `native-local-threading`、`native-sector-completion` 和 `native-layout-handoff`，各由同名 `.mk` 显式选择。测试对象不编入默认产品。冻结资格构建显式纳入 `benchmark/benchmark.mk` 及其三份认证保存态续跑依赖；该入口不参与默认构建。本次不引入 TSQR 专用代码、Z₂ 专用试验或反向演化测试，也不改变上游独立实验。

小样本完整资格作业 **2117461** 已成功。七个原生测试和自动路由/显式单列各两组 CLI 均通过；独立 NumPy 精确对角化核对保存态，未归一化、保相位的最大 L2 误差为 `9.465e-15`，开关对照最大 L2 为 `1.483e-15`，最大矩误差为 `5.063e-14`（验收门槛 `1e-10`）。单行 LQ 的隔离 A/B **2117359** 在旧实现稳定触发数值失败，修复后 20 项通过，最大误差 `4.112e-14`。早期阶段各自的小规模证据及生产源码身份见 [验证记录](../records/zn-mainline-optimization/validation.json)。

56-site 正式验证分别用双列 χ256（2117617，16 节点 / 1024 ranks / 4 线程，父网格 512×2，子组固定一列）和单列 χ1024（2117618，16 节点 / 512 ranks / 8 线程，父网格 256×2，子组固定两列），各 20 步、tile32、截断容差 `1e-10`。2026-11-13 19:03（北京时间）只确认两组通过约五分钟启动检查，之后停止主动跟踪。尚无这两组的完整轨迹、端到端提速或物理峰值内存结论；Gitea 完整构建 CI 也须以本 PR 的实际 head 为准。
