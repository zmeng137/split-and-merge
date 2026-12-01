# 统一集群入口

用户只选择算力集群；同一个科学 JSON 不写架构、节点数、MPI 进程数、线程数、数学库或队列。悬铃木使用 `sam.job.v2`，Torus 使用 `sam.swap_ising.v1`。两种科学任务都使用下面的命令：

```sh
sam-submit --cluster compute-a --params job.json --prepare-only
sam-submit --cluster compute-a --run-prepared /absolute/attempt
sam-submit --cluster compute-a --status /absolute/attempt
# 或一次完成准备和提交：
sam-submit --cluster compute-a --params job.json
```

准备完成会打印 `Attempt: /absolute/attempt`。切换集群只修改 `--cluster`；每个集群分别生成适合本平台的运行计划，不跨集群搬用旧计划。`cluster.json` 记录集群名称、后台命令配置与启动器身份，提交时复核。提交之后查询状态不会再次提交。未知集群、配置变化、错误集群或准备文件变化会报错，不自动重投。

提交后，本地后台可能已开始运行，调度后台也可能仍在排队；只有各后台的完成回执才表示计算完成。状态命令的调用参数相同，返回内容保留各后台的本地进程或调度器状态。

## 管理员配置

统一前端通过已安装的后台启动器执行。安装位置、站点资源、队列、资格验证和环境装载在后台配置中维护。前端应安装在能够访问这些启动器、输入和运行目录的管理端或登录节点；它不自行建立 SSH 连接或复制远端数据。

示例注册表（路径均需替换为实际安装路径）：

```json
{
  "schema": "sam.clusters.v1",
  "default_cluster": "compute-a",
  "clusters": {
    "compute-a": {
      "backend": "x86",
      "command": ["/opt/sam/local/bin/sam-submit-backend", "--state-root", "/work/sam/local-runs"]
    },
    "compute-b": {
      "backend": "donau",
      "command": ["/opt/sam/donau/tools/sam-submit"]
    }
  }
}
```

`command` 是参数数组，不经过 shell 字符串拼接；第一个元素必须为绝对路径。Donau 条目指向已验证安装的原启动器，继续读取其受验证的站点配置。不要指向新的统一前端自身。保持旧安装和启动器不动，在独立前缀安装统一入口：

```sh
python3 source_tree.py circuit
PYTHONPATH="$PWD/build/circuit-source/tools" python3 -B -m sam_submit.install \
  --config /absolute/clusters.json --prefix "$HOME/.local/opt/sam-front"
"$HOME/.local/opt/sam-front/bin/sam-submit" --cluster compute-b --params job.json
```

x86 安装器自动生成 `clusters.json`、`bin/sam-submit-backend` 和统一的 `bin/sam-submit`，默认集群名称为 `local`。该安装内部注册表也属于资格回执，修改后须重新安装验证；需要自定义集群名称或多个后台时，使用上面的独立前端前缀与外部注册表。直接运行 Python 模块时，`SAM_CLUSTERS` 指定注册表路径。

x86 后台固定 **1 节点、8 个 MPI 进程、每进程 1 个数值线程**，使用 OpenBLAS。Torus 的所有逻辑张量共享该进程组，但保留独立存储租约和完整内存准入；同组门按现有执行机制顺序运行。灵晟保留原有资源规划、数学库及调度策略。

管理员可在后台环境设置 `SAM_X86_MEMORY_BYTES`，限制本机任务的总内存预算（整数，至少 1 GiB）。该值只会收紧主机/cgroup 预留后的可用预算，不是内存预留，也不能绕过启动前的容量检查。固定较小额度可避免小算例的准备计划依赖整机空闲内存的细小波动。生产任务的实际 cgroup 峰值仍需另行取得。

## 后台原生接口

两种任务、两种平台均使用：

```sh
sam.out science-plan --job JOB --output SCIENCE
sam.out plan --job JOB --deployment DEPLOYMENT --output PLAN --scientific-plan SCIENCE --performance-profile
# 后台按 PLAN.resources 配置 MPI 后执行：
sam.out run --plan PLAN --thread-api BACKEND_API --performance-profile-root PROFILE
```

这些路径和后台参数由提交器补齐，不要求普通用户填写。Torus 可指定 `--result-root`，默认使用计划旁的 `result/`；线路结果路径仍来自后台准备的 job。`PLAN.job.json` 是计划配套任务；`scientific-plan.json` 是科学报告，不能传给 `run`。Torus 不支持 `--resume` 或 `--diagnostic-retention`；线路保留原有续算/诊断契约。

两种平台和任务均支持上述 profiler 开关，保留各路径已有的进度输出供动态图使用。
x86 并行也输出 QR/LQ、SVD、回乘、合并和门作用的实际边界；
沿用 `sam.frontend_event.v1`，字段及并行显示规则见 [FRONTEND-JSON.md](FRONTEND-JSON.md)。
记录容量默认 200 万条/进程，可在 plan 时用 `--performance-profile-capacity N` 调整；
内存与运行时按该冻结容量执行，详见 [PROFILING.md](PROFILING.md)。

旧 `swap-plan`、`swap-run` 是兼容别名；已准备的旧 Torus 冻结命令原样执行。旧 x86 `run --job` 及无集群绑定的准备目录保留兼容。旧 `--installation` 只适用于未显式指定集群的本机调用，不能覆盖已有 `cluster.json` 的任务。旧灵晟后台启动器的 positional job/`--record` 等接口仍由原后台提供；新统一入口使用上面的公共选项。

主程序统一叫 `sam.out`，但各架构仍需分别编译、安装、资格验证。同名不表示二进制可以跨架构运行。本次源码修改和本机验证不表示已更新远端安装。
