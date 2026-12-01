# 文件输入与 connected 测量开发验证

日期：2026-09-28。本页记录功能开发阶段的本地验证；该实现随后经用户确认纳入 `sam-input-connected-20260928` 源码冻结，见 [冻结说明](FREEZE.md)。冻结阶段不改运行源码，通过 SHA256 复核与这些测试对应的实现一致。计算 v19.2、测量 v27.3 保留为父基线；新功能需要重新编译封装，尚未部署。

## 已实现

- 独立 OpenQASM 2.0 文本解析器、受控 qelib1、用户 gate 展开、参数表达式、编号映射、执行层生成和来源回执。`qasm` 与已有四种来源互斥。
- 接入已有 QSIM 与 QSIM 文件包解析，两个文本入口共用物理边和 A/B/C/D 检查，并沿用原有 P/Q 规划、IR 及执行内核。文件线路的控制器层数取自后端编译结果。
- 两种测量入口支持 `connected: true`：复用 AB、A、B 查询，按状态范数归一化后相减；保持原始查询标识与顺序、同位点算符顺序、原并行收缩内核。
- 独立测量的最终汇总和跨进程校验已同步识别 connected 值，避免底层计算正确但汇总误取原始 AB。旧原始收缩值/指纹仍保留，连通结果另有明确字段和指纹。

输入与输出细节见 [线路文件契约](CIRCUIT-FILE-INPUTS.md)、[connected 契约](CONNECTED-CORRELATORS.md)。

## 本地证据

| 检查 | 结果与范围 |
|---|---|
| 独立 QASM 解析器 | 严格 GCC/C++17 编译，8 组、200 条断言通过；覆盖相位、广播、自定义门、语法拒绝及累计扩张边界 |
| 原论文源文件 | 用户提供 tar 中 8 个 QASM：4 个在显式 defer-terminal 下解析；4 个在源行明确拒绝不支持的 if；这不等于它们都满足 SAM 拓扑 |
| QASM 任务契约与态对照 | 3,096 项检查通过：实际任务解析、文档示例、精确小态复振幅、门方向、编号映射、barrier、四种 matching、P/Q 拒绝、来源互斥及规范 JSON 往返 |
| QASM 正式接入契约 | 20 个实际后端接入用例通过（5 个接受、15 个拒绝），含规范 JSON 往返；3 份 Draft 2020-12 Schema、5 份实测来源回执与 4 个公开 JSON 示例验证通过 |
| QSIM 兼容 | 11,793 项既有回归通过，包含包内编号映射、来源指纹和错误定位 |
| Python 输入与源码组合 | 5 个控制器/打包回归通过；两种组合树逐字节核验、生产依赖闭包和 Python 3.9 语法检查通过；示例与 schema JSON 字段核对通过 |
| 输入接入编译 | 本机 Linux MPI 工具链下，两种覆盖层的 job contract、product service、job plan JSON 共 6 项严格语法编译通过 |
| Connected 契约/数值 | 实际 C++ 契约与 Python 输入校验通过；乘积态、Bell 态和复数非归一化态，串行及并行批量收缩与独立稠密参考一致 |
| Connected 最终结果 | 5 个汇总回归通过，覆盖此前复现的错误原始值、NaN、缺失/重复查询和跨进程不一致；复核未发现遗留问题 |
| 本地 MPI 测量 | 独立测量程序严格编译通过；48 种组合通过：1/2 进程、乘积/Bell 态、已验证/现场收缩范数、single/batch/parallel、shared-rank0/per-rank；检查实际 result 与 campaign/suite 汇总 |

独立审查提出并修复了累计 barrier 输出绕过上限、QSIM 模板残留 QASM 来源、connected 汇总误取 AB、connected 跨进程校验遗漏。测试还发现并修复了 QASM 回执因原输入键顺序导致规范 JSON 往返指纹变化的问题。回归通过后完成复核。

详细开发测试和日志保留在发布仓库之外：项目根目录 `tools/sam_input_development/` 与 `reports/sam-input-development-20260928/`。报告包括 `contract-green.json`、`qsim-regression.json`、`input-linux-syntax.json`、`input-artifacts.json`，以及 `qasm-parser/`、`connected/` 下的数值、构建、MPI 和审查修复证据。

## 验证边界

本轮没有在灵晟上编译、安装、提交或进行性能测量；QASM 输入验证使用实际编译后的 IR 与独立小态参考，没有重跑完整线路主程序。测量 MPI 验证使用本机合成检查点，不代表鲲鹏/KML 目标环境验收，也不证明新的性能改善。

本机 Clang 严格检查被现有 third_party/json.hpp 的 deprecated-literal-operator 警告阻断；旧 Stage7 测试源在 GCC 严格警告下还存在 range-loop-construct 警告。本轮未修改第三方或历史测试来放宽检查，相关失败日志单独保留，不能宣称这些历史完整套件通过。受影响生产模块的严格 GCC 检查及本轮独立数值测试通过。

完整部署仍需按原流程重新编译、生成安装清单与回执，并在目标环境做最小算例验收。开发对象和可执行文件按明确清单清理，日志及源文件保留；清理记录在上述报告目录。

## 2026-09-29 PR 审查修复

新增的 20 个 QASM 表达式拒绝用例先复现带引号的 `pi` 被误接受，再验证 token 类型修复。独立解析器现在为 8 组、220 项断言通过；实际 QASM 任务/IR/小态对照 3,096 项及 QSIM 回归 11,793 项重新通过。connected 和数值内核未改。本次日志为发布仓库外的 `reports/sam-input-development-20260928/pr-contract-fixed.json`、`pr-qsim-fixed.json` 与 `qasm-parser/pr-quoted-expression-{red,green}.log`。旧冻结清单和旧包代表修复前的可追溯快照，当前清单已单独更新。
