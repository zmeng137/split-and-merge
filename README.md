# SAM

本分支为 **`pauli-propagation`**：在主支上增加[反向 Pauli 演化与 MPO 测量](docs/pauli-propagation.md)。这是独立开发分支，完整 28-site 三层验收尚未完成；默认主线入口不启用反演，未合并到 `main`。

2026-11-25新增：[Z7单列资源规划与启动衔接](docs/zn-resource-planning.md)。按已验证测速选择相近配置，支持固定节点数；保持χ、截断与认证精度，保留原输入/输出布局接口。该策略显式启用，性能范围和本地/原生验证边界见文档。

2026-11-16主线更新：[自适应SVD与直接测量](docs/ZN-ADAPTIVE-SVD-MEASUREMENT.md)。当前选定 `sam-v26-combined-20261115` 的710个生产文件已映射至本仓库稳定目录，精确来源与验证边界见该说明。下列较早冻结记录保留历史语境。

当前源码冻结为 **swap/Torus 与悬铃木更新（2026-10-19）**。Torus 使用 swap 演化和直接测量；悬铃木支持行/列分块及当前资源、搬运优化。见[冻结说明](docs/FREEZE.md)和[验证记录](records/swap-sycamore-freeze-20261019.md)。

量子线路计算、保存 MPS 的独立测量与 Born 采样。当前源码按功能保留一套选定实现；历史实现与测试记录通过 Git 历史追溯，不再并列保存版本目录。

日常维护以本仓库的 **`main` 主干**为准；QSIM、QASM 和 connected 已在主干源码中，压缩包只是冻结提交的导出。实验方案保存在 `experiment/*` 分支，只有验证并确认采用的改动才合入主干。v28 已保留在 `experiment/measurement-v28`，不参与默认实现。目录、分支和交付规则见 [主干与实验分支](docs/BRANCHES.md)。

| 目录 | 用途 |
|---|---|
| [common/](common/) | 计算与测量共用的源码、构建和运行依赖，只保存一份 |
| [circuit/](circuit/) | 当前计算实现相对共享源码的专用文件 |
| [measurement/](measurement/) | 当前测量与采样实现的专用文件 |
| [参数接口](docs/PLATFORM-PARAMS.md) | JSON 输入规范、部署边界与调用方法 |
| [前端模式与进度 JSON](docs/FRONTEND-JSON.md) | 并行/串行选择、QR/SVD边界事件及增量进度查询 |
| [QASM 接入契约](docs/QASM-CONTRACT.md) | 文件输入、编号、末端测量、Schema 与回执示例 |
| [串行增量 QR 与布局优化](docs/SERIAL-INCREMENTAL-QR.md) | 可选串行中心移动、转置 QR、分块收缩、批量路由及验证范围 |
| [通用 ZN 主线优化](docs/ZN-MAINLINE-OPTIMIZATIONS.md) | rank 内线程、扇区分配、布局复用、宽 SVD 与边界证书 |
| [资源策略](docs/RESOURCE-POLICY.md) | 当前配置选择、内存规划及未验证边界 |
| [提交规划流程](docs/SUBMISSION-FLOW.md) | 先由 JSON 推导矩阵规模，再由灵晟/x86 适配层匹配资源 |
| [验证与来源](docs/VALIDATION.md) | 当前改动、验证结果及历史来源 |
| [χ8192 作业优化说明](docs/Z7-TFIM-CHI8192-2088719.md) | 7×8 TFIM 作业 2088719 的启用/关闭开关、选版依据及精度范围 |
| [Linux x86 单机](docs/x86.md) | 相同科学 JSON 的 1N 8R 1T 悬铃木、Torus 与测量后台 |

悬铃木和周期二维 Ising 都通过[统一集群入口](docs/CLUSTERS.md)使用 `plan → run`。Torus 输入为 `sam.swap_ising.v1`，参数和输出见[周期 Ising](docs/TORUS-ISING.md)。旧环形并行、MC 与完整波函数测量实现已从当前源码移除。

## JSON 输入

用户入口为 `sam-submit --cluster 集群名 --params params.json`，悬铃木和 Torus 共用准备、提交及状态命令，平台差异放在后台配置。旧灵晟后台继续兼容 `sam-submit job.json`。独立测量仍可使用部署后测量包中的 `tools/sam_measure_bench/submit.py --params params.json`；x86 统一入口也保留该类输入。

接入示例见 [线路 JSON](docs/params/circuit.json) 和 [测量 JSON](docs/params/measurement.json)。示例中的路径和部署字段需要由受信任的后台填写；准备阶段可能查询节点，去掉 `--prepare-only` 会提交作业。

## 源码与构建

两种平台按用途使用相同的可执行文件名，主程序统一为 **`sam.out`**：

| 文件名 | 用途 |
|---|---|
| `sam.out` | 主计算入口；灵晟生产构建包含原有 I/O 性能记录，支持悬铃木线路与 Torus swap |
| `sam-context.out` | 灵晟启动上下文、文件系统和运行环境检查 |
| `sam-qualify.out` | x86 显式安装资格验证 |
| `sam-measure-bench.out` | 保存 MPS 的独立测量与 Born 采样 |
| `sam-checkpoint-overlap.out` | 检查点 overlap 工具 |

辅助程序按职责区分，文件名不再包含平台标记。x86 安装到 `bin/` 后保持同名。
编译器、数学库、平台身份和构建目录仍分别配置；不同架构的二进制不能混用或放入同一目录相互覆盖。
x86 固定 1N 8R 1T，包含悬铃木线路、Torus swap 和独立测量；线路保留最多 27 sites 的测试配置限制，Torus 按实际张量与内存准入。QR、SVD 与底层进程选择继续使用共用实现。

完整部署包中的外部 `sam_lingsheng.validation.campaign` 适配层也必须将主程序和上下文程序依次登记为 `sam.out`、`sam-context.out`，并重新生成构建与安装回执。已冻结的旧部署、旧任务回执及绑定历史提交的修复工具保持原身份，不直接改名后沿用旧哈希。

相同文件集中在 `common/`，有差异的当前实现保留在对应功能目录。使用根目录 `source_tree.py` 组合完整源码；不要直接在这三个目录中编译或运行入口。组合后的 `sam/` 包含算法与分布式运行实现，`sam_lingsheng/` 包含平台实现，`tools/` 包含运行和构建入口，`third_party/json.hpp` 保留原版权声明。

这是生产源码仓库，**不是可直接提交到灵晟的完整部署包**。源码组合也不生成部署包或安装回执。部分旧部署入口依赖外部部署包中的模块；原 `bundle.py create` 要求独立 Git 根目录，不能直接用于组合后的目录。部署需完整封装并重新验收，不能覆盖既有部署后沿用旧哈希。当前数值与资源变化详见冻结记录。

在仓库根目录先生成源码副本（Python 3.9+）：

```sh
python3 source_tree.py circuit
python3 source_tree.py measurement
```

输出位于 Git 忽略的 `build/circuit-source/` 和 `build/measurement-source/`。它们保持原有相对路径，计算和测量使用各自选定的文件。重复组合保留未变文件的时间戳和编译缓存；检测到副本中的手工修改时会拒绝覆盖。应编辑 `common/` 或对应功能目录的正式源码，再重新组合。`--output` 仅允许指定本仓库 `build/` 下的子目录。

普通写入异常后可重新执行；若进程被强制结束并留下 `.sam-source-tree.lock`，先确认没有组装进程，再删除该锁重试。文件与目录互换等结构调整应选择一个新的输出子目录。

在 Linux 及相应 C++17、MPI、ScaLAPACK/BLAS 工具链中使用原生产构建入口：

```sh
# 在 build/circuit-source/ 内构建线路程序和生产启动上下文。
make -f Makefile -f config/lingsheng.mk \
  -f sam_lingsheng/validation/site.mk -f sam_lingsheng/validation/telemetry.mk \
  SAM_LINGSHENG_OPT_LEVEL=3 \
  SAM_LINGSHENG_SOURCE_COMMIT="$(git rev-parse HEAD)" \
  -j4 sam-lingsheng-validation-binaries

# 在 build/measurement-source/ 内构建独立测量与采样入口。
make -f tools/sam_measure_bench/build.mk \
  -f tools/sam_integrated/measurement-lingsheng.mk \
  BUILD=build/measurement EXE=bin/sam-measure-bench.out -j4 all
```

编译参数与链接库沿用原配置；本轮文件解析器和 connected 汇总模块已加入生产源码依赖清单。根 Makefile 仅保留灵晟生产入口，默认目标为 `sam-lingsheng`。本地测试使用的通用 `sam-job` 独立入口、旧开发测试目标和未被使用的历史 benchmark 构建规则已移除。`generic`、`local` 名称的底层模块仍有灵晟调用，不能按名称删掉；`sam_lingsheng/validation/` 中的启动上下文、文件系统检查和 I/O 观测也是生产依赖。`tools/sam_measure_bench/benchmark.cc` 是实际测量程序。

## 冻结与资源边界

[CURRENT.json](CURRENT.json) 记录选定实现及来源。约 12 万维 SVD 暂选 32 节点、128 进程、每进程 32 线程、8×16 网格，来源是独立 120000 方阵的 67 分 17.36 秒测试。SAM 对应档位性能和实际峰值内存仍未验证，整体资源规划暂定，超过 128 节点未实测；128 不是代码硬上限。后续配置选择与内存规划一起修订。

仅提交当前源码、构建/运行依赖、接口示例和简要验证记录；开发测试、原始运行日志、检查点、下载包、二进制及缓存留在发布范围之外。旧目录、原包清单和历次报告可在来源提交中找回。
