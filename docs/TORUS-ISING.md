# Torus Ising：swap 演化与直接测量

当前采用开链规范 MPS 的 swap 方法计算双方向周期方格。二维物理边界仍为周期边界；分块与物理轴置换由保存的 swap 计划控制。旧环形并行演化、异步 MC 和完整波函数收缩测量入口已删除，历史代码可从 Git 找回。

## 科学输入

输入 schema 为 `sam.swap_ising.v1`，模型为
\(H=J\sum_{\langle i,j\rangle}Z_iZ_j+h\sum_iX_i\)，采用 Pauli 矩阵和 \(\hbar=1\)。每条无向最近邻边只计一次。铁磁约定 `-J0 ZZ` 对应 `J=-J0`。

```json
{
  "schema": "sam.swap_ising.v1",
  "grid": {"rows": 5, "columns": 5},
  "hamiltonian": {"J": -1.0, "h": -2.0},
  "evolution": {"dt": 0.05, "steps": 20},
  "initial_state": {"kind": "uniform_ry", "theta": 0.25},
  "partitions": [
    {"name": "P", "columns": [[5,1],[2,3],[4]]},
    {"name": "Q", "columns": [[1,2],[3,4],[5]]}
  ],
  "numerics": {"chi_max": 64, "trunc_tol": 0.0}
}
```

这是格式示例，不是性能或精度保证。行列均至少为 3。选择用户分组时，恰好提供两个有序分块方案，每个方案完整覆盖所有列，不能重复或遗漏。列编号从 1 开始，顺序具有意义，不作循环排序。内部站点编号为 `(column-1)*rows+row`，其中 row 从 0 开始。初态可用 `zero` 或 `uniform_ry`；后者为每站点 `cos(theta/2)|0>+sin(theta/2)|1>`。

选择普通自由路由时，删除整个 `partitions` 字段，改为：

```json
"routing": {"mode": "auto_pairs"}
```

其余科学字段和 `sam.swap_ising.v1` schema 不变。`routing` 与 `partitions` 必须二选一，同时提供或都不提供会报错。自由路由由内部生成初始两列块及奇数列的单列块，并在演化前编译完整操作计划；不自动启用纠缠提取。常驻块最多两列，临时块最多三列，支持奇偶行列。整列物理维度随行数指数增长，因此可运行尺寸仍由整数、计划展开和实际资源准入决定。

普通自由路由与用户分组使用同一资源规划入口，根据各自操作、矩阵形状、存储存活期和站点资源配置选择节点、rank、线程、计算网格及 NEXT 存储布局。输入无需指定这些资源，两种模式也不保证得到相同分配。当前生产入口只接受普通自由路由；研究分支的 CAMPS 提取和动态 WORLD 包络不属于这个输入契约。

每个时间步采用二阶 Strang 演化。编译器生成中心移动、合并、物理轴置换、拆分和门操作；实际操作数以 `scientific-plan.json` 为准。宽矩阵共轭转置后做分布式 QR，再恢复所需分解的路径保留。存储进程组与计算进程网格分别规划，不能为完全匹配下一次输入而任意细碎切分。

## 测量与输出

初态及每个完成时间步直接计算 `norm2`、归一化 `mz=<sum Z>/N` 和 `mz2=<(sum Z)^2>/N^2`。`mz2` 不是 `mz` 的平方。该路径没有 MC 参数，也不构造完整波函数用于正式测量。有限键维度截断误差和时间离散误差仍需独立分析。

`result/measurements.csv` 保存 steps+1 行测量；`operations.jsonl` 按完成边界保存操作和通信统计；`summary.json` 分开记录演化、测量、记录 I/O、最终导出和总方法时间。`final-mps/manifest.json` 及分片保存最终 MPS。成功必须同时具备进程退出 0、完整结果和身份/维度/长度契约；失败不自动重投。生产发布不重新扫描全部张量做独立数值自检。

## 提交

在已验证的新安装中使用：

```sh
sam-submit --cluster compute-a --params ising.json --prepare-only
```

去掉 `--prepare-only` 才提交，也可用 `--run-prepared` 启动返回的准备目录。用户只选择集群，部署和队列由后台配置提供。`science-plan` 先生成科学计划，再由一次 `plan` 生成紧凑 v2 资源计划；正式执行为 `run`。x86 与灵晟使用相同科学 JSON 和流程，x86 先固定 1N 8R 1T。旧 `swap-plan/swap-run` 保留为兼容别名。参见[集群入口](CLUSTERS.md)、[提交流程](SUBMISSION-FLOW.md)、[内存策略](SWAP-MEMORY-POLICY.md)。旧 `sam.torus_ising.v1` 显式拒绝，不能仅更名后假定科学计划等价；旧任务继续使用其原冻结安装。

目标 24/25 site 的性能及独立参考记录见[冻结验证记录](../records/swap-sycamore-freeze-20261019.md)。56 site 大规模性能、最终发布树的全规模目标平台重测和实际 cgroup 峰值未验证。
