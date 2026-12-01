# Pauli propagation：反向演化与测量

状态：**实验开发分支，尚未完成完整 28-site 三层 Mz/Mz² 验收**。
分支从 Gitea `main` 的 `a4d12f2f826d588bdd0a72ebac51cc150ad68694` 创建，
包含已合入的资源规划 PR #42。不得把此前平台验证当作本次主支组合后的完整原生验收。

## 实现范围

用户显式选择反演和深度。固定编译门序列决定算符窗口和来源，准备池在独立资源上
反向构造算符；正演到源时刻后原 MPI 进程驻留并接管测量。也支持读取保存 MPS，
先封存算符池再测量。准备、等待、接管、收缩、发布及总墙钟分开记录；并发时间不可相加。

原生算符路径保留复数双精度、分布式 QR/LQ/SVD/GEMM 和原 1e-13 截断阈值，
不增加 MPO bond 上限，不通过降低精度换取速度。MPS χ 和 MPO bond 是不同参数。
Python 实数 Pauli 构造器保留为独立参考入口，不悄悄替换原生后端。

完整矩按全格点单点与点对加权汇总，包含对角恒等项。仅在程序满足相应平移对称性时
去重；28-site Z7 示例每层为 4 个单点和 54 个不同点对代表项，三层 174 个绑定。
缺项、重复、窗口/身份不符不能输出完整成功结果。保存第20步态配原17→18/19/20
算符的测速必须标记 `performance_only`，不能冒充第18～20步物理轨迹。

已有优化包括：就绪任务队列、精确公共前缀/独立后缀共享、重列子组并行、矩阵形状与
通信成本描述、列算符预转换、列内 MPS 布局复用、批量收缩及异步状态发布。
按实际尺寸、资源和内存准入选网格并保留回退；冷启动预测不足不表示已经实现最佳配平。
跨查询持久布局缓存、准备池回收空闲正演资源等仍有待完善。

## 构建与接入

`python3 pauli_propagation/assemble.py` 复用根 `source_tree.py` 的当前 circuit 源码清单，
叠加此功能的六个检查点读取文件，生成 `build/pauli-propagation/{core,overlay}`。
`source-manifest.json` 逐文件认证实际输入；不会复制旧版完整 SAM 核心或覆盖默认源码。
`core/canonical-source.json` 是本次组装清单，不是历史平台资格回执。

主支与先前实验核心的可选接口有差异：当前主支没有独立 ZZ 路由 workspace 选项和
正演 layout-handoff 选项；默认值沿用主支，非默认请求明确拒绝。主支未提供的正演
gate 路由细项记为 `null`、`details_available=false`，不编造零耗时。MPO 收缩与算符
准备自身的细粒度 profiler 保留。该适配不把实验核心的其他 SVD/路由改动覆盖到主支。

`python3 pauli_propagation/build.py build/pauli-propagation --dry-run` 检查清单及构建目标。
默认 Linux x86 构建使用 `mpicxx`、ScaLAPACK LP64、OpenBLAS、OpenSSL、OpenMP，
保持 C++17、O3、严格警告和禁用 fast-math。`--workers` 必须在实际 CPU 亲和性范围内。
依赖/参数/编译器不变时复用对象。三个生产程序：

- `native-live.out`：正演源态或保存态恢复、驻留测量、完整矩与 profiler。
- `prepare-workflow.out`：算符窗口构造及持久准备工作组。
- `program-compile.out`：从 SAM 输入编译明确的门序列。

灵晟构建显式指定 `--backend kml`、已认证的 `--compiler` 和一组 `--library` 链接参数；
实际 HPCKit 环境和库路径由部署提供。已有 Donau 支持文件保留历史工具链/安装身份，
必须为新部署生成有效回执；不能原样沿用旧路径、旧哈希或旧作业授权。

平台启动器提供 `live_workflow.py` 所需的完整 spec，包括认证 program、`reverse`、
`reverse_depth`、`moment_scope=full_register`、allocation、forward、preparation、
measurement、控制器内存和绝对 deadline。`launch_argv` 必须对应已经获准、互不重叠的
分配与真实绑核；不能把一条裸 mpirun 命令当作资源准入。已有底层调用为：

```sh
python3 build/pauli-propagation/overlay/live_workflow.py SPEC.json SPEC_SHA256 BOOTSTRAP_BYTES OUTPUT
```

spec 路径、哈希、预算和输出均由本次部署填写。保存态额外需要来源 program、manifest
和分片认证信息。本分支没有自动申请节点、自动重启或自动选择反演深度的新增入口。
通用底层与平台接线已经存在；统一前端勾选后的产品化部署仍不能视为完整验收通过。

### 读取某一步保存的态，输出物理步结果

例如，从第 16 步的矩阵乘积态（MPS）出发做两步泡利传播（PP），输出第 17、18 步的
平均纵向磁化及其二阶矩。输出使用完整线路的物理步号。

1. 将顶层 `program` 和 `program_sha256` 指向完整目标线路的编译文件及其 SHA-256 摘要。
   设置 `reverse=true`、`reverse_depth=2`、`performance_only=false` 和
   `moment_scope="full_register"`。
2. 在现有 `saved_state` 中将 `checkpoint` 指向第 16 步已发布、测量完成的保存态目录，
   例如 `checkpoints/step-000016`，重试时选择带完成标记的实际代次。填写其
   `manifest_sha256`、来源程序 `program` 及 `program_sha256`、来源代码和可执行文件摘要，
   以及读取预算。令 `completed_steps=16`，从该清单的 `state.completed_operation` 复制
   `completed_operation`。这是测量操作在编译线路中的序号，从零开始计数。
3. 用上面的工作流命令运行。恢复时核对清单、完成标记、分片、实际测量边界和自旋顺序。
   若保存态由较短的来源程序导出，还会核对两份程序直至该步的演化与路由操作。
4. 读取 `moments.json` 或 `result.json` 中的 `moments`。两行的 `source_step` 都是 16，
   `physical_target_step` 分别是 17 和 18，`matched_time=true` 表示已核对物理时间。
   `mz` 是所选格点平均纵向磁化的期望值，`mz2` 是该平均磁化平方的期望值。
   有限键维数产生的源态截断误差仍会传递到两行结果。

原生入口按该测量步实际列序读取 v2 检查点，允许每个张量含一列或两列。
旧版 `sam.zn_mps.final_state.v1` 沿用自然顺序单列的格式约定。

含普通正演前段的轨迹统一测全体格点。若只需部分格点，可在保存态工作流设置
`moment_scope="selected_sites"` 和 `sites`，整个输出窗口都按这些格点归一化。
将 `performance_only=true` 显式打开可复现旧的错步测速，数值写入
`performance-moments.json`，物理结果列表为空。

若计划在完整 20 步结束后任选一步读回，正演的 `checkpoint` 配置采用
`every_steps=1`、`async_io=true`、`keep_last=20`，并保留生产这些状态的编译程序文件。
每步各有独立完成标记；默认 `keep_last=1` 会在新一步发布后清理更早的代次。

以下标准库测试覆盖步号、窗口门序及可观测量定义。

```sh
python3 -B -m unittest discover -s pauli_propagation/tests -p test_matched_steps.py -v
```

Linux 原生数值对照入口为 `pauli_propagation/tests/native_saved_steps.py`。
用 `--help` 查看所需的已构建目录、新输出目录和三个实际分配的物理核。

已在一份冻结的 7×8、键维数 1024 的 20 步线路上复核窗口。
第 16 步对应操作 1291，生成第 17、18 步两套目标查询。
每步覆盖 56 个自旋和 1540 个不同的自旋对，利用七行平移对称性后两步共需 456 个独立查询。
这项检查运行到查询计划编译。目标线路 SHA-256 摘要为
`ac110213314a8de6ffaa0a2e4914ab7cfe5220431fcaee2cb2ed73e6821d5e09`。

4×3 单列、键维数 16 的原生对照使用非零相互作用和 Clifford 门角。
从异步写出的第 1 步检查点读回，第 2、3 步全格点磁化二阶矩分别为
0.8738831715895814 和 0.08333333333333336，与普通正演的绝对差分别为
4.44×10⁻¹⁶ 和 2.78×10⁻¹⁷。两步同时通过独立完整态的一阶矩和二阶矩对照。

另一组 3×3 使用一般门角。自动路由将第 1 步状态存成两组张量，物理列分别为
`[3,2]` 和 `[1]`。从该状态读回得到第 2、3 步全格点磁化二阶矩
0.5076859090877417 和 0.43219151206808526。两步的一阶矩和二阶矩相对于独立
完整态的最大绝对差为 3.89×10⁻¹⁵。

## 已取得的验证（不同源码与范围，不能互相替代）

| 证据 | 实际覆盖 | 边界 |
|---|---|---|
| 灵晟 2223648 | 3×3、χ16、J=0：正演0～1，反演1/2/3层得到2～4完整矩；45查询，独立解析最大差1.78e-15；原rank接管 | 小规模特例，不证明相互作用大态性能 |
| 灵晟 2229651 | 28 site、χ512、7节点，保存第20步态的一层10查询；优化前后差4.48e-16 | 性能验证，不是三层174项；不是第18步物理结果 |
| x86 10783 | 28 site、χ64、16物理核/128GiB预算；普通0～20，反演前缀0～17一致；接管及Z14的一、二层查询 | 仅2/174；第三层算符准备超时，完整尾部矩缺失 |
| x86 10796 | 两SWAP方向小规模稠密数值控制通过 | 实际CPU争用后停止，无可信同范围速度比较；原生准备优化未完成 |

10783 普通最后三步正演加测量约74.752秒；反演分支运行约1812.54秒截止仍未完成。
已完成准备阶段中SVD约占89.5%。尚无完整三层净加速证据，不能把10查询的约12秒
最大组活跃时间当作完整三层测量时间。共享cgroup峰值不能当作本任务独占内存峰值。

本次只整理和发布独立开发分支：不重新正演、不提交HPC任务、不合并主支。
原始日志、MPS/矩阵、二进制、凭据和实验源码副本均不进入该分支。
