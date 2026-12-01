# 统一集群入口与 QR 修复集成验证

2026-10-22，基于 `f0a032014d033083667b5d91a2064d57e7e6791a`，按用户要求将统一集群入口、x86 Torus 接入、QR 进程网格修复和灵晟转置崩溃保护一并整理为 PR。源码提交不代表已合并或部署整个新版本。

## 已接入的 QR 修改

- 宽矩阵走共轭转置 QR 时，同时镜像进程网格与 `rank_order`，保持各元素的进程归属。当前热点布局从 `1×128` 对应地转为 `128×1`，通过局部分块转置直接构造下一步描述符，无额外整矩阵跨节点搬运。
- 核心 SVD 保留独立资源和父通信器映射；即使 grid/tile 相同但 rank_order 不同，也不会错误地复用布局。返回因子恢复原网格。
- 同网格转置保留有界 `PZTRANU` 分块、tile 对齐与 LP64 整数/字节计数保护，避免此前整块转置路径的计数溢出。当前宽矩阵 QR 使用镜像局部转置，不再经过原先崩溃的整块库调用。
- 内存规划同步计入镜像 rank 的 padding、TAU、独立核心、输出恢复和会话元数据。必要的 MPI 失败协调和内存准入仍保留。

调用链已核对为 `SwapExecutionBindings::Options → native MPS split → FactorizeScalapackNativeBalancedSvdConsuming`；两平台构建都包含该实现。没有加入强制关闭 KML TSQR 或改变其数值回退策略的配置。

## 证据及复核

当前三个关键源文件与此前灵晟构建/测试回执逐字节匹配：

| 源文件 | SHA256 |
|---|---|
| `common/sam/platform/scalapack_native_factorization.cc` | `8c48a3ba3b3035288ba4b21e2860af63a6760bf4785ddc596f2b0a3d0dfc9978` |
| `common/sam/platform/bounded_transpose.h` | `3d48152747f1781434a8989fda63db06d273932901e8b9f884b6a779b523488c` |
| `common/sam_lingsheng/native_resident_memory.h` | `4dc16f8456b6f0c2118d7bb21c6d151f37153681f0c192bd412302ed7a91df74` |

灵晟已有证据：开发作业 `1939590` 的 20 个独立 LAPACK 数值/内存用例通过，覆盖非默认 rank 顺序、显式/默认核心映射、空分片、截断、秩亏和输出原布局；旧网格负对照 `1939541` 按预期失败；有界转置覆盖检查与旧整块溢出负对照通过。回执保存于仓库外 `experiments/torus56-factor-grid-20261022/collect_final-result.json`。这是已保存结果，本轮未重新查询远端作业。

本轮重新运行当前正式 header 的 GCC、Clang 严格编译、边界/覆盖检查及旧溢出负对照，全部符合预期；只读专项审查未发现阻塞项。当前所有编译输入还与[统一入口小算例验证](cluster-interface-20261022.md)的完整 x86 构建快照一致，因此已有悬铃木、Torus 实际运行及独立数值比对包含这些 QR 修改。

本轮复核记录在仓库外 `reports/sam-cluster-qr-pr-20261022/`；开发测试、日志和测试二进制不进入 SAM。临时检查二进制已清理。

## 边界

本轮未重跑完整新源码的 BiSheng/HMPI/KML 构建及整套 Donau 提交流程。此前正式 56-site 作业的启动记录不能证明完整 20 轮完成，也没有正式大矩阵加速比或本作业 cgroup 峰值验收。秩亏输入仍可能触发 KML 的安全 QR 回退，此次修复不声称消除所有数值回退。

`CURRENT.json` 与 `SOURCE-MANIFEST.json` 已同步到本次集成范围；合并仍须当前 PR 的 Gitea CI 成功。
