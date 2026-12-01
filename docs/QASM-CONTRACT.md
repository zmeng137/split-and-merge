# SAM OpenQASM 2.0 接入契约

适用：源码冻结 `sam-input-connected-20260928.1`。API 名称 `sam`，部署目录 `SAM`；采用既定的 Donau＋鲲鹏 KML 提交流程。本契约补充已有 [参数接口](PLATFORM-PARAMS.md)。本地源码已冻结，尚未部署；旧计算 v19.2 二进制不能直接处理新增输入。

## 1. 输入方式与职责

网页上传 `.qasm` 后，由前端或可信后台按 UTF-8 读取原文，放进 `params.json` 的 `qasm.text`。后台调用已安装的入口：

```bash
sam-submit --params params.json
```

线路来源结构为 `sam.job.v2` → `qasm` → `sam.qasm.v1`。SAM 编译为现有线路 IR，随后沿用分块规划、资源准入、Donau 提交和 MPS 计算。平台跟踪原提交入口产生的作业记录；平台不再给该入口外包第二层调度作业。

| 责任方 | 负责内容 |
|---|---|
| 前端 | 收集 QASM 文件、拓扑、必要的编号映射与精度设置；保留文本和源行；显示后端诊断 |
| 可信后台 | 管理文件/账户权限、工作目录、安装版本和队列；写 JSON；调用 SAM；跟踪 attempt 与 Donau 作业 |
| SAM | 严格读 JSON；解析和展开 QASM；校验物理边及 P/Q 布局；生成可信执行层和资源计划；执行计算 |

SAM 的 `qasm` 对象不接收文件路径、URL、Base64 或已展开矩阵。平台读取上传文件后嵌入文本；原文件名可存于平台自己的记录，不能自行增加 `qasm.path`、`qasm.filename` 等键。读取时保留换行、注释及可选 BOM，避免行号和原文哈希被无意改变。

`--prepare-only` 仍是原准备流程，会涉及安装、资源及平台检查；它不是纯离线的 QASM 语法检查接口。本契约没有新增 HTTP 路由或独立验证命令。

## 2. JSON 字段

完整最小输入见 [qasm.json](params/qasm.json)。必须恰好选择 `experiment`、`circuit_ir_v2`、`qsim`、`qsim_package`、`qasm` 中一种来源，切换来源时移除原来源对象。

| 路径 | 类型、必填及默认值 | 语义 |
|---|---|---|
| `schema` | 必填字符串 `sam.job.v2` | 外层任务版本 |
| `job_id` | 必填非空字符串 | 用户任务标签，不能当成 Donau 作业号 |
| `qasm` | 必填对象 | 独立线路来源 |
| `qasm.schema` | 必填字符串 `sam.qasm.v1` | 来源版本 |
| `qasm.text` | 必填字符串 | 以 `OPENQASM 2.0;` 开始的源文本，可先有空白、注释或 BOM |
| `qasm.topology` | 必填对象 | 当前 SAM 支持的交替长短列几何 |
| `qasm.topology.tall_height` | 整数，必填，≥2 | 长列比特数，短列为该值减 1 |
| `qasm.topology.width` | 整数，必填，≥1 | 总列数 |
| `qasm.topology.trim_rightmost_bottom` | 整数，必填，≥0 | 从最右列底部裁掉的比特数；不裁也要写 0 |
| `qasm.site_order` | 可选整数数组 | `源比特索引 → SAM site ID`，省略为恒等映射 |
| `qasm.measurement_policy` | 可选，默认 `reject` | `reject` 或 `defer-terminal`，见第 5 节 |
| `qasm.u_convention` | 可选，默认 `qiskit` | `qiskit` 或 `paper-su2`，见第 4 节 |
| `partition_program` | 必填，沿用现有契约 | 按列提供候选分块，后端选择可用布局及转换序列 |
| `execution.retention` | 必填，沿用现有契约 | QASM 不包含 χ 和截断精度；由此字段提供 |
| `measurement` | 可选，原入口默认关闭 | SAM 自己的测量请求，与 QASM `measure` 不同 |
| `output` | 可选，沿用原入口规则 | 运行路径由可信后台/控制器绑定 |

`qasm` 及其 `topology` 的字段是封闭集合，未知键报错。所有整数必须以 JSON 整数写出，例如 `3`；`3.0`、`"3"`、`true` 都不能替代整数。可选字段省略表示使用默认值，`null` 不表示省略。

候选分块写法：`schema="sam.partition_program.v1"`、`unit="columns"`、`selection="min-regroup-count"`、非空 `candidate_layouts`。每个候选含唯一非空 `layout_id` 和正整数 `group_sizes`，其和等于总列数。精度示例：

```json
"execution": {
  "retention": {
    "kind": "tolerance-with-cap",
    "maximum_bond_dimension": 10000,
    "truncation_tolerance": 1e-10
  },
  "mps_output": "final"
}
```

这是一种精度配置示例，χ 上限不保证达到指定保真度或可装入任意节点。其余 retention 类型、存储和测量选项继续按通用契约校验。节点数、rank 数、工作路径等不从 QASM 推断或填写在 `qasm` 中。

## 3. 几何、编号与 A/B/C/D

列从 0 开始，偶数列高度为 `h=tall_height`，奇数列高度为 `h−1`。令 `w=width`、`t=trim_rightmost_bottom`：

```text
N0 = ceil(w/2)*h + floor(w/2)*(h-1)
N  = N0 - t
0 <= t < h - ((w-1) mod 2)
N0 <= 1,000,000
```

所有 `qreg` 声明的量子比特总数必须等于 N，包括未施加门的比特。SAM site ID 按“先行、后列”遍历实际存在的点，删除裁剪点后连续重新编号；不是按列连续编号，也不能仅凭整数相差 1 判断是否相邻。

例如 `h=3,w=3,t=0` 对应 8 个点：

```text
          列0  列1  列2
行0        0    1    2
行1        3    4    5
行2        6    —    7
```

此例的物理边为 A：`(0,1),(3,4)`；B：`(3,1),(6,4)`；C：`(1,2),(4,5)`；D：`(1,5),(4,7)`。端点顺序是 SAM 的规范顺序，原 QASM 的控制端/目标端语义由导入器保留。

多个 `qreg` 按声明先后连接为一个源索引序列，每个寄存器内按索引递增。`site_order[i]` 给出第 i 个源比特对应哪个 SAM 点；数组必须覆盖 N 个点，不能重复或越界。[编号映射示例](params/qasm-site-order.json) 交换源 0、1：`h q[0]; cx q[0],q[1];` 实际作用于 SAM 的 1、0。

QASM 不需要用户标注 A/B/C/D。导入器按原操作顺序和依赖生成执行层，不同 matching 切换执行层；不强制 ABCD 周期。所有展开后的双比特门必须连接声明几何中的物理边。后端还要求每个执行层能由候选分块容纳，不能以“语法合法”代替这一检查。`barrier` 按保守的全局融合边界处理；代码可能加入恒等补全或末端承载层，因此编译层数不等于源文件行数或量子线路 cycles。

[54 比特布局示例](params/qasm-54-layout.json) 使用 `(5,4)×6` 几何与 `[5,2,5] ↔ [4,2,2,4]` 候选布局，含少量覆盖 A/B/C/D 的示意门。它用于核对输入和布局，不是完整的 54 比特、20 cycles 随机线路，也不是性能算例。

## 4. 支持的 QASM 子集和相位

| 内容 | 当前规则 |
|---|---|
| 文件头 | `OPENQASM 2.0;`，大小写敏感；不接受 QASM 3 |
| 寄存器 | `qreg/creg`，声明后使用；按寄存器广播时检查维度和比特别名 |
| 原语 | `U(theta,phi,lambda)`、`CX` |
| 标准库 | 只读取内嵌的 `qelib1.inc`；其他 include 名称拒绝，不打开服务器文件 |
| 自定义门 | `gate` 声明后使用，有界、非递归展开；展开后仍须满足物理连接 |
| 参数 | 有限实数、`pi`、四则运算、幂、括号、`sin/cos/tan/exp/ln/sqrt`；角度为弧度 |
| 注释、边界 | `//` 注释、空白和 `barrier` |
| 非幺正/控制 | `reset`、`if`、`opaque` 拒绝；measure 规则见下一节 |

内嵌 qelib1 包含 `u3,u2,u1,cx,id,x,y,z,h,s,sdg,t,tdg,rx,ry,rz,cz,cy,ch,ccx,crz,cu1,cu3`。没有声明的名称报错；例如需要 `swap` 时应自行提供合法的 `gate` 定义，或由上游展开。多比特宏可解析不代表其展开线路满足 SAM 物理边。

默认 `qiskit` 下，U 原语采用以下矩阵（这里按通常输出行、输入列展示）：

```text
U = [[cos(theta/2),             -exp(i*lambda)*sin(theta/2)],
     [exp(i*phi)*sin(theta/2),   exp(i*(phi+lambda))*cos(theta/2)]]
```

`paper-su2` 再乘 `exp[-i*(phi+lambda)/2]`。标准门始终按用户提供的原论文 qelib1 宏定义展开，不按名称替换成别的库的矩阵，也不自动消除整体相位。相位约定进入回执；跨工具比较复振幅时需保持一致。原 qelib1 字节 SHA256 为 `d5daa23fa05f73acd0a140ea0e0db587d80ecc47038776f133aeb20a926ae0e0`。

## 5. 末端测量与后续 MPS 测量

`reject` 是默认值：任何 `measure` 都拒绝。

用户明确设置 `defer-terminal` 时，接受线路末尾的一组 Z 基测量，保存量子比特到经典位的映射。输出仍是**执行这些测量之前的纯态 MPS**；此设置不触发采样、塌缩或经典寄存器计数。

首个 measure 之后不能再出现量子门；barrier 可保留。重复测同一量子位、重复写同一经典位、中途测量和条件控制均拒绝。允许只测部分量子位，也允许不按索引顺序写经典位。

[末端测量示例](params/qasm-defer-terminal.json) 声明 `a[2]`、`b[6]`、`c[2]`，交换源 0、1 的 SAM 编号：

| 源测量 | 源索引 | SAM site ID | 经典目的位 |
|---|---:|---:|---|
| `measure a[0] -> c[1]` | 0 | 1 | c[1] |
| `measure a[1] -> c[0]` | 1 | 0 | c[0] |

后续通过已有独立测量入口读取保存的 MPS，设置 shots、seed 或 connected 等查询。后台按回执将完整 SAM 样本投影到经典位；如选择按 `c[1]c[0]` 展示，此例取 SAM 样本位置 1、0。原生结果不自动产生这一格式，也不为未测经典位伪造量子测量结果。SAM connected 规则见 [测量契约](CONNECTED-CORRELATORS.md)，与 `qasm.measurement_policy` 独立。

## 6. Schema 与后端校验的界线

交付三个 JSON Schema（Draft 2020-12），以本地文件解析相对 `$ref`，不需要访问在线 schema 服务：

1. [sam.qasm.v1.schema.json](contracts/sam.qasm.v1.schema.json)：完整 QASM 来源字段形状。
2. [sam.job.v2.qasm-profile.schema.json](contracts/sam.job.v2.qasm-profile.schema.json)：外层 QASM 接入增量约束，检查来源互斥、必要外层字段及分块字段形状；**不是完整通用任务 Schema**。execution、measurement、output 的完整语义仍由原 SAM 契约检查。
3. [sam.qasm_import.v1.schema.json](contracts/sam.qasm_import.v1.schema.json)：后端导入回执中平台可读取的必需字段；不是提交输入，也不替代内部编译关系校验。

Schema 的 `default` 只是说明，不会替用户补值。标准 JSON Schema 可能把 `3.0` 判为 integer，而 SAM 要求 JSON 整数类型。`maxLength` 按字符计数，不能代替 UTF-8 字节上限。Schema 也不理解文本内的门、qreg 数量、物理边、编号映射关系或 P/Q 可执行性。

完整外部 JSON 不超过 16 MiB，源文本本身不超过 16 MiB；转义和其他字段会占空间，不能把 16 MiB 文件必然可上传作为保证。现有严格读入拒绝重复键、NaN/Inf 和非法数字。其他编译边界包括：

| 限制 | 上限 |
|---|---:|
| quantum/classical 寄存器总位数（各自） | 1,000,000 |
| 源 token、累计展开调用（各自） | 1,000,000 |
| 输出操作位点条目与测量记录累计 | 1,000,000 |
| 输出 token/经典寄存器名累计字节 | 16 MiB |
| 表达式/门展开嵌套深度（各自） | 128 |
| 每个表达式 token | 4,096 |
| 每个 gate 参数/量子位形参数量（各自） | 1,024 |
| 导入阶段补全后的逻辑/传输记录累计预算 | 1,000,000 |

这些是拒绝超限输入的上限，不是保证任意上限输入能通过内存准入或实际执行。

## 7. 返回记录与错误处理

导入结果不是另一个同步计算 API。原提交流程返回 attempt 信息并在原记录中保存作业号；返回 0 或拿到作业号只表示相应准备/提交阶段成功。平台按原 Donau 状态机制判断后续完成。

后端来源清单的 `source_mode` 为 `embedded_qasm`，其 `qasm_import` 对象包括：

| 字段 | 用途 |
|---|---|
| `schema="sam.qasm_import.v1"` | 回执类型 |
| `source.text_sha256` | JSON 解码后完整源文本的 UTF-8 字节 SHA256，包含保留的注释/换行/BOM；不是 JSON 文件哈希 |
| `source.topology/site_order` | 实际采用的几何、展开后的编号映射 |
| `source.u_convention/measurement_policy` | 实际采用的默认或显式策略 |
| `source.terminal_measurements` | 源行、源索引、SAM site、经典寄存器及索引 |
| `source.state_semantics` | 固定 `before_terminal_measurements` |
| `source.source_operations` | 展开操作的源调用行/token，以及源和 SAM 位点；barrier 也可出现在其中 |
| `resolved_fingerprint` | 编译后逻辑线路标识，16 位十六进制字符串 |
| `lowering` | 原有 IR 转换回执，保留源门与执行层的关系；平台可当作追溯附件 |

实测生成的回执见 [terminal-import.json](contracts/examples/terminal-import.json)。它只证明示例经过本地解析/规划，不是集群提交或科学结果。另有计划中的 `circuit_summary.num_sites/layer_count` 供控制器读取；这是后端生成的可信派生值，用户不能把它作为输入参数。

本回执中的 `resolved_fingerprint`、lowering 中的两个线路 fingerprint 都是 16 位十六进制字符串。外层来源清单中的 `job_fingerprint` 则是原有 uint64 JSON 数值。JavaScript `Number` 不能精确表示所有 uint64；后台应保留原始 JSON 或无损整数表示，页面只把它们当标识，不做数字计算。SHA256 与这些标识的用途不同，不能互换。

当前错误是异常/命令 stderr 诊断，没有新增统一的 `{code,line,message}` 错误响应协议。平台保留完整原始诊断，可附友好解释；不要按一条英文全文写成永久兼容接口。

| 可观察诊断特征 | 含义与处理 |
|---|---|
| `OpenQASM line <n>:` | 语法、门、表达式、include、measure 或限制错误；n 是源行，宏错误通常定位调用行 |
| `QASM_SOURCE:` | 来源字段、策略、编号或导入预算问题；部分缺失必填键还可能由 JSON 库先报告 |
| `QASM_SITE_COUNT` | qreg 总数与拓扑站点数不等 |
| `QASM_NON_NEIGHBOR line=...` | 门端点经映射后不是合法物理边 |
| `requires exactly one circuit source` | 同时提交多个来源或缺少来源 |
| `not contained by any candidate` | 已编译层不能由所给候选分块容纳 |
| `unknown field` | 未定义字段；核对拼写或移除不属于 SAM 输入的 UI 元数据 |

QASM 不携带 QSIM 的 time 标签，因此不同 matching 连续出现通常会切层，不应期待报“同一个 time 混合 ABCD”的 QSIM 错误。失败时保留参数和诊断，避免平台自行删门、补 SWAP、重编号或改拓扑后静默重新提交。

## 8. 后台验收清单与版本边界

- 确认安装包包含本轮 C++ 解析器及提交控制器更新；旧包不能凭新文档获得能力。
- 使用四个公开 JSON 示例核对来源、编号、末端测量和 54 比特布局；用交付资料中的反例确认逐项拒绝。
- 对形状检查通过但语义错误的输入，仍调用真实 SAM 解析/规划；保留源行提示。
- 对 deferred measure 显示“测量前 MPS＋待执行测量映射”，后续采样单独提交。
- 保留任务参数、来源回执、编译层数及 Donau 记录，区分准备、提交、完成状态。

计算 v19.2、测量 v27.3 作为父基线保留；本轮契约及示例与新的功能冻结绑定，见 [CURRENT.json](../CURRENT.json) 与 [冻结说明](FREEZE.md)。目标环境编译、完整安装及最小算例验收仍待实际执行。本轮没有改变 SVD、MPS、并行收缩内核或资源策略。
