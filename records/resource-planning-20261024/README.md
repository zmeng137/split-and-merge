# 串行资源规划证据

本 PR 只新增串行增量 QR 的大中小档资源规划，保留其必需的单 MPI SVD 与固定核心规划支持。

- `circuit/tools/sam_resources_catalog.json`：三档串行资源、六次既有计时及原二进制哈希。完整物理层 5 是选择目标，准备层和 closing record 不计入。最大实测核心为 16384 × 16384。
- `large-planning-validation.json`：此前 17 项只读检查中的 8 项串行子集。原记录对应源码和二进制已标明，不作为当前 PR head 的新验收。χ4096 的 128 节点只是验证上限，检查结果为无可行候选。
- `publication-validation.json`：当前本地配置规则、并行输入拒绝、源码清单和组装检查。当前 PR head 的完整 Ubuntu 构建状态以 Gitea Actions 为准。

并行版的零空间修复、资源推荐、计时记录和专项回归不在本 PR 中。本次未新增科学作业；原始外部实验目录未改动。大 χ 的历史 χ2048 串行记录只用于生成候选，估计分数不代表完整层或作业时间。

详细用法和边界见 `docs/CALIBRATED-RESOURCES.md`。
