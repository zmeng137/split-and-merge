# Pauli propagation（开发分支）

在 SAM 主支上增加反向算符演化与 MPO 测量。此目录是当前选定实现；默认
`circuit`、`measurement` 源码视图和启动入口保持原样，不默认启用反演。
是否反演及反演深度由用户选择，不按预测收益自动减少或关闭反演。

完整说明见 [功能、构建和验证边界](../docs/pauli-propagation.md)。

| 目录 | 内容 |
|---|---|
| `runtime/` | 原生 MPI/ScaLAPACK 算符构造、MPO 收缩、正演接管、全矩汇总、调度和 profiler |
| `core/` | 此功能需要的检查点读取接口及分块支持；仅覆盖反演构建视图 |
| `platform/x86/` | Linux 物理核/内存准入、rank 绑定及进程树内存记录 |
| `platform/lingsheng/` | 已有 Donau 角色启动、内存域和资格支持；部署依赖需重新绑定 |
| `mpo_backward/` | Python/NumPy 实数 Pauli 参考构造器，非原生生产后端 |

```sh
python3 pauli_propagation/assemble.py
python3 pauli_propagation/build.py build/pauli-propagation --dry-run
# Linux x86，已配置 MPI + ScaLAPACK + OpenBLAS 的获准构建环境：
python3 pauli_propagation/build.py build/pauli-propagation --workers 4
```

组装仅生成被 Git 忽略的源码视图，不提交作业、不运行物理计算。构建与运行使用
独立、经核验的平台分配。该分支保留开发状态，完整 28-site 三层验收尚未完成。
