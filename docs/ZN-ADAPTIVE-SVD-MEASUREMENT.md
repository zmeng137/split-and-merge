# 当前主线：自适应 SVD 与直接测量

本次把用户选定的 `sam-v26-combined-20261115` 同步到稳定的 `common/`、`circuit/` 布局。在细长切口上，求解器现在可以直接选择完整 SVD，避免先执行两轮无效随机尝试；近简并弱谱簇采用带残差、正交性及未计算谱尾证据的距离认证；直接测量按实际工作区预算和物理项规模分配工作进程并复用环境。

本分支包含 PR #38 的线程、扇区配平、布局衔接和宽矩阵优化，可作为它的后续完整审查版本。Gitea main 基线为 `b355ec2744de77826344cffdcf6daf200c681c89`。本次没有修改上游已有的独立 QR 实验，也没有引入 TSQR/MGS、隐式转置或 Z₂ 支线。

## 数值与运行策略

- 物理 `trunc_tol` 与证书允许的态距离是独立参数。已选运行配置使用 `trunc_tol=1e-10`、`SAM_ZN_SVD_STATE_DISTANCE_TOL=0.005`、`SAM_ZN_SVD_CLUSTER_GAP_MULTIPLIER=2`；这些是显式运行配置，不代表所有入口的默认值被改成相同数值。
- 达到输入给定的 `chi_max` 时仍按既定策略继续，输出实际丢弃权重、未满足 tol 和谱簇边界冲突，不能把证书通过解释为物理截断达到 `1e-10`。
- 有界重试首次将幂迭代次数增加100%，下一次将子空间宽度增加20%；必要时保留完整 SVD。自动转置使用严格 `n > 1.5*m`，整数判定避免溢出和浮点边界误判。
- 细长完整路径依据矩阵形状、各电荷可用秩和预算选择；不固定节点数、键维度或某一保存态。
- 测量保留 NORM、mz、mz² 负载、内存准入、MPI错误协调和现有阶段 profiler；工作区 ledger 不等同于实际节点内存峰值。

## 来源与验证边界

710个生产源文件与 GitHub `feature/sam-measurement-adaptive` 的 `4861e8bb294a3856bcddf18252d726ccc6a94e9c` 中选定清单逐项匹配。逐文件仓库路径与SHA256见 [source-binding.json](../records/mainline-adaptive-svd/source-binding.json)。其中709个实现文件与历史被测安装一致，`config/lingsheng.mk` 是源码模板；目标安装的工具链身份单独固定。历史产品 SHA256 为 `c68966ddde9f79e0cf0819a427f20fe9654ced4d7e3d4f8c870bafa52478e07b`。

历史验收2131400（严格编译及原生控制）、2131369（跨节点）、2131421（χ1024十步）均记录成功。独立解析/小态控制通过 `1e-10`；56-site完整轨迹没有精确态参考。χ1024实测配置N16/R512/T8、父网格256×2、子网格cols2、tile32，总耗时2596.143→2484.533秒，减少4.30%；测量3.232→3.581秒，本例未提速。145个切口因χ上限未满足物理tol，最大舍弃约4.915%。这些是历史案例，节点不同且部分逐电荷秩不同，不能当作同矩阵ABBA性能证明。

本次同步不重新运行HPC科学任务。当前PR的完整Linux/MPI构建CI须单独通过；当前合并产品的大χ完整演化收益、实际cgroup峰值内存仍为 `NOT_VERIFIED`。运行中的2130898仍使用先前产品，本PR不会切换它。

## 本地回归入口

```sh
python3 -B circuit/tools/sam_zn_validation/portable.py --jobs 4
python3 source_tree.py circuit
python3 source_tree.py measurement
python3 -B build/circuit-source/tools/sam_zn_validation/portable.py --jobs 4
```

可移植控制覆盖精确弱双重简并、解析扰动、跨电荷聚合、隐藏谱尾拒绝、缩放、物理tol、χ上限、重试溢出、严格1.5边界、细长路径和空电荷预算；数值编译保留严格警告、`-Werror`、禁止fast-math及禁用FMA收缩。开发控制与生产构建分开。

现有原生优化兼容性测试另接入已发布的cluster/gap控制并同步100%重试预期；其入口仍为 `native-optimization-compatibility.mk`。本次Windows本地回归不替代该MPI原生测试。
