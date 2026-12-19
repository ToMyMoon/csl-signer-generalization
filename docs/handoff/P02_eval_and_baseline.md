# P02：正式训练／评估流程与 E0 参考基线（里程碑 M2）

你是本项目的执行工程师，工作目录为 `.`。所有命令都用 `.\.venv\Scripts\python.exe` 运行。

本任务有三个目标：

1. 建立正式、配置驱动的训练和评估流程；
2. 在 V1 上用交叉验证确定主干超参并冻结；
3. 跑出 E0 参考基线。

**本任务全程不得在 test 上评估。**

## 0. 必读

1. `AGENTS.md`
2. `docs/project_roadmap.md`（第 3–5 节；D5、D6、D7 是硬约束）
3. `docs/handoff/reports/P01b_completion_report.md`
4. `data/splits/README.md`
5. `docs/gru_overfit_sanity_20261130.md`

现有代码：`src/datasets/landmark_sequences.py`、`src/models/masked_gru.py`、`src/training/sanity.py`、`scripts/train.py`、`scripts/evaluate.py`、`configs/gru_overfit_sanity_20261130.yaml`。尽量复用，不重复实现。

## 1. 数据与输入

- 划分清单：`data/splits/protocol_v1/V1/{train,val,cv_groups}.csv`。本任务只用 V1；V2 留到 M6。
- 特征：`data/processed/protocol_v1_features_20261130/`。
- **E0 输入**：与 sanity check 相同，即身体参考分配后的左右手图像相对 xyz（126 维）加逐点 mask（42 维）。使用完整序列，用时间 mask 处理补位，缺失点置零并带 mask，不插值。

## 2. 要实现的内容

### 2.1 表示接口

在 `src/features/` 中建立一个按名称选择的"表示"接口：配置中的 `representation.name` 决定从批次的原始手部、身体数组和 mask 生成模型输入。本任务只实现 `e0_hand_image_xyz`。

接口要预留好位置，M3 会在这里加入 E1–E4（局部手形、身体相对坐标、网格量化等），届时不需要改动训练代码。

### 2.2 主干

扩展 `src/models/masked_gru.py`（或新建同目录模块），支持以下可配置项：层数、隐藏维度、单向／双向、dropout、按真实帧平均池化。

M2 只用 GRU 家族，不引入 Transformer 或其他架构。

### 2.3 数据增强（可选的训练超参，作用在原始坐标上）

- 对同一帧的手部和身体坐标施加同一个小幅仿射变换（缩放、平移、小角度旋转）；
- 时间重采样（速度抖动）；
- 随机丢弃整帧。

增强只作用在原始坐标上，在表示变换之前进行，这样 M3 的各种表示都受到同样的增强。缺失点在增强后必须仍然保持缺失。

### 2.4 训练器

- 由 YAML 配置驱动：小批量、AdamW、权重衰减、固定轮数，按验证 Top-1 选择最佳 checkpoint。
- 种子要设置到 Python、NumPy 和 PyTorch，并开启确定性运算；使用 CPU。
- 记录每轮的训练和验证损失、准确率。
- 入口：`scripts/train.py --config <yaml>`。旧的 sanity 配置必须仍能按原行为运行，可以在脚本里按配置字段分派到不同流程。

### 2.5 评估

`scripts/evaluate.py --config <yaml> --checkpoint <path> --split val`，在独立进程中运行。输出：

- Top-1、Top-5；
- 宏平均逐类准确率；
- 逐人员准确率；
- 混淆矩阵（CSV 和 PNG）；
- 逐样本预测（含 Top-5）；
- 最易混淆的类别对列表（按混淆次数排序，附中文词）。

**test 保护**：`--split test` 必须同时满足两个条件才允许运行：传入 `--final-test`，且配置中 `stage: M6`。否则直接报错退出。为此新增单元测试。

### 2.6 交叉验证与汇总

新增脚本，按 `cv_groups.csv` 的四折自动依次训练和评估，并输出各折和平均结果。另新增汇总脚本，对多个种子、多个折给出均值 ± 标准差。

## 3. 实验步骤

### 步骤 A：泄漏检查

用随机打乱后的训练标签训练一次 E0，验证集 Top-1 应接近随机水平（47 类约 2.1%）。如果明显高于随机，停止并排查。

### 步骤 B：超参选择

在 V1 上用 4 折交叉验证，训练种子固定为 0，做小规模网格搜索，总数不超过 24 组。建议的维度：

- 隐藏维度 {64, 128}
- 层数 {1, 2}
- 单向或双向
- dropout {0, 0.3}
- 增强：关闭或轻度

可以先粗筛再细化，但总数不超过 24。

选择标准：4 折平均验证 Top-1；差距小于 1 个百分点时，选参数更少的配置。固定的 val（08、10 号人员）只作参考，不参与选择。所有尝试过的配置和结果都要记录，包括表现差的。

### 步骤 C：冻结主干

把选中的配置写入 `configs/backbone_v1.yaml`，标注 `frozen: true`。内容包括：主干、优化器、学习率、轮数、批大小、增强方式和 checkpoint 选择规则。M3–M5 的所有表示都将沿用这份配置。

### 步骤 D：E0 正式结果

用冻结配置、训练种子 [0, 1, 2]，分别在固定 val 和 4 折交叉验证上运行。报告各指标的均值 ± 标准差、逐人员结果，以及最易混淆的前 10 个类别对。

## 4. 记录

- `experiments/01_baseline/README.md`：E0 结果摘要。
- `docs/experiment_log.md`：追加一条完整记录。
- `docs/research_plan.md`：Stage 1 状态。
- README 当前状态。
- roadmap M2 的状态。

结果文件放在 `outputs/m2_baseline_<日期>/` 下，不覆盖已有产物。

## 5. 禁止事项

- 不在 test 上评估，不查看 test 人员的图片。
- 不实现 E1–E9 的特征，也不引入 GRU 家族以外的主干。
- 不修改 D1–D8、划分清单和历史特征。
- 不把交叉验证或 val 结果称为 test 成绩或最终 SI 成绩。不同时说明划分时，不要报告单个准确率数字。

## 6. 停止条件

- 泄漏检查失败；
- 所有配置的交叉验证 Top-1 都低于 5%（可能有流程错误）；
- 训练集准确率始终无法明显上升；
- 旧 sanity 配置无法复现原结果。

## 7. 完成报告

写入 `docs/handoff/reports/P02_report.md`，包括：

1. 修改和新增的文件。
2. 泄漏检查结果。
3. 完整的超参搜索结果表。
4. 冻结配置及选择理由。
5. E0 的固定 val 和 4 折交叉验证结果（均值 ± 标准差）、逐人员结果、易混淆类别对。
6. 每次训练的耗时。
7. 验证命令和测试结果。
8. 做出的假设和偏离提示词之处。
9. 剩余风险。
