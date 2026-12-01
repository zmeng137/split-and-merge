# 线路文件输入：QSIM 与 OpenQASM 2.0

本页对应已确认的源码冻结 `sam-input-connected-20260928.1`，见 [冻结说明](FREEZE.md)。计算 v19.2、测量 v27.3 是父数值基线；`CURRENT.json` 记录本轮文件输入和 connected 功能。目标环境编译、安装与验收仍待执行。

后台正式接入请以 [QASM 接入契约](QASM-CONTRACT.md) 的字段、编号、测量、回执及错误规则为准；本页提供 QSIM/QASM 总览。

外部入口仍为 `sam-submit --params params.json`。任务 schema 仍为 `sam.job.v2`，线路来源必须在 `experiment`、`circuit_ir_v2`、`qsim`、`qsim_package`、`qasm` 中恰好选一个。文件由前端/可信后台读取为 UTF-8 原文，放入 JSON；后端不根据用户提交的路径读取文件。显式线路必须提供 `execution.retention`，其余分块、资源准入、Donau 提交均沿用原流程。

## OpenQASM 2.0 来源

```json
"qasm": {
  "schema": "sam.qasm.v1",
  "topology": {"tall_height": 3, "width": 3, "trim_rightmost_bottom": 0},
  "u_convention": "qiskit",
  "measurement_policy": "reject",
  "text": "OPENQASM 2.0; include \"qelib1.inc\"; qreg q[8]; h q[1]; cx q[1],q[0];"
}
```

完整任务见 [qasm.json](params/qasm.json)。这是文件来源输入，不需要用户手动展开门、写矩阵或给每个门标注 A/B/C/D。

| 字段 | 规则 |
|---|---|
| schema | 必须为 `sam.qasm.v1` |
| text | 原始 OpenQASM 2.0 文本；上限 16 MiB，完整外部 JSON 仍受原 16 MiB 限制 |
| topology | 必填交替长短列拓扑；三个字段都必填，规则与现有 SAM 拓扑一致 |
| site_order | 可选整数数组；源比特索引到 SAM site ID 的双射，不提供时使用 SAM 默认编号 |
| measurement_policy | 默认 `reject`；或显式选择 `defer-terminal` |
| u_convention | 默认 `qiskit`；或 `paper-su2`，详见下文 |

多个 `qreg` 按声明顺序连续编号，各寄存器内按索引递增。`site_order[i]` 表示第 i 个源比特对应的 SAM site ID；长度必须等于总比特数，不能重复、缺失或越界。所有双比特门在完成编号映射后检查物理连接，门的控制端/目标端保持原语义。未知字段报错。

## 语法与门

独立 C++ 文本解析器支持 `OPENQASM 2.0`、`qreg/creg`、内置 `U/CX`、受控内置的 `qelib1.inc`、用户 `gate` 定义、寄存器广播、参数表达式及 `barrier`。自定义门展开为单/双比特门，然后复用同一套拓扑和 P/Q 分块检查；自定义三比特门并不绕过展开后的物理边限制。

参数表达式支持有限实数、`pi`、`+ - * / ^`、括号及 `sin/cos/tan/exp/ln/sqrt`。限制文本、token、语法递归、展开操作数以及补全后的线路记录数；不允许无限递归或无界宏展开。只接收受控的 `qelib1.inc`，不打开任意 include 文件；`opaque`、`reset`、`if` 与未定义门明确报错。

库中的门按原论文附带的 `qelib1.inc` 宏定义展开；不把宏名称直接替换成可能相位不同的矩阵。`U` 的默认 `qiskit` 约定是

`[[cos(theta/2), -exp(i*lambda)*sin(theta/2)], [exp(i*phi)*sin(theta/2), exp(i*(phi+lambda))*cos(theta/2)]]`。

用户提供的 arXiv:1707.03429v2 论文公式采用 `Rz(phi) Ry(theta) Rz(lambda)`；选择 `paper-su2` 时对上述 U 矩阵乘以 `exp(-i*(phi+lambda)/2)`。选择的约定进入来源回执和指纹；同一个宏的累计整体相位会被保留。跨工具比较完整复振幅时应明确使用同一约定。

## 测量边界

默认 `measurement_policy="reject"` 时，任何 QASM `measure` 都报错。

显式选 `defer-terminal` 时，只接受线路尾部的 Z 基测量，并保存 `源比特 → SAM site → 经典寄存器/位` 映射。**计算输出是末端测量之前的纯态 MPS，不是塌缩后的状态或已经执行的经典寄存器结果。** 采样仍需调用已有测量入口，并按回执映射解释/投影完整比特串；本轮不自动提交额外测量作业，也不生成 QASM 经典寄存器计数文件。中途测量、条件控制、重复测量比特或重复写目的位都明确拒绝。

## 拓扑、执行层与 P/Q 检查

QSIM 的显式 `time` 内，双比特门必须属于同一 A/B/C/D 集合，且不能重复占用比特。QASM 没有这个时间标签：按原操作依赖生成执行层，分组不同时切换执行层；不要求固定 ABCD 重复序列。`barrier` 是保守的全局优化边界，不跨越它融合单比特门。

两个解析器共用物理边与 matching 校验，再进入现有 `ResolvedCircuit` 校验、线路 IR 转换和动态分块规划器。非法物理边报告源行及端点；P/Q 等候选布局无法容纳某层有效双比特门时，在规划阶段报错。不会自动插入 SWAP、更换声明的几何，或为了通过校验改动线路。

## QSIM 兼容入口

```json
"qsim": {
  "schema": "sam.qsim.v1",
  "topology": {"tall_height": 3, "width": 3, "trim_rightmost_bottom": 0},
  "text": "8\n0 h 1\n1 cnot 1 0\n"
}
```

原 `qsim_package` 也保留：包内 `.qsim` 是执行来源，`.py` 中静态 `QUBIT_ORDER` 用于编号映射，不执行 Python；其中可选 `.qasm` 依然只是附件，不能与本页独立 `qasm` 来源混淆。`tools/sam_import_qsim_package.py` 可将原目录/ZIP 装入任务 JSON。

## 来源及控制器

规范任务 JSON 保留原文。导入回执保存文本 SHA256、编号映射、源行与编译关系，进入任务指纹和 `source_manifest.json`。QASM 回执键为 `qasm_import`；QSIM 为 `qsim_import`。文件导入计划增加后端计算的 `circuit_summary.layer_count`，Python 控制器读取该值；核验计划时会重新编译、对照，不能由用户随意填写层数。

新增 C++ 模块需要重新编译及封装，不能只把新 JSON 交给旧 v19.2 二进制。本地源码冻结不代表灵晟安装、MPI 执行或性能验收已完成。
