# P01：冻结评估协议并补齐十人数据（里程碑 M1）

你是本项目的执行工程师，负责在仓库 `.` 中完成本任务。本任务只做数据与协议，**不训练任何识别模型**。

## 0. 开始前必读

按顺序阅读，不要猜测项目结构：

1. `AGENTS.md`（工作规则，必须遵守）
2. `README.md`
3. `docs/project_roadmap.md`（总纲，尤其是第 3 节冻结决策 D1–D8）
4. `docs/research_plan.md`、`docs/pilot_protocol.md`
5. `docs/data_expansion_batch01_20261111.md`、`docs/development_landmark_quality_20261111.md`
6. `configs/next_development_batch.yaml`、`configs/development_landmarks_20261111.yaml`
7. 现有工具：`scripts/inspect_public_data.py`、`scripts/plan_development_batch.py`、`scripts/finalize_development_batch.py`、`scripts/extract_landmarks.py`、`src/datasets/remote_zip.py`、`src/datasets/landmark_sequences.py`，以及 `tests/`

优先复用现有脚本和函数，不重复实现；确需修改时，保持与旧配置和旧产物的兼容。Python 环境用 `.\.venv\Scripts\python.exe`。

## 1. 背景

数据集为 NationalCSL-DP v3 Figshare 公开版，共 10 位手语者，每人每词一条抽帧序列，图片 256×256。目前只下载了 Participant_01–03 的 47 类正面序列（141 条、2,352 帧），并已提取 MediaPipe 手部与身体关键点。Participant_04–10 只核对过 ZIP 目录，没有下载图片。01–03 在开发中看过，不能做最终测试人员。

## 2. 任务

### 步骤 1：人员角色（必须在下载 04–10 任何图片之前完成）

按 roadmap 的 D2 执行。对 Participant_04 到 Participant_10，先核对仓库里实际使用的参与者 ID 字符串，再计算 `sha256("signer_split_20261130:" + participant_id)`，按十六进制串升序排序：前 2 人为 test，接下来 2 人为 val，其余 3 人加上 Participant_01–03 为 train。

再按 D6，把 8 位非 test 人员用同样方式排序（键为 `sha256("signer_cv_20261130:" + participant_id)`），依次每 2 人分为一折，共 4 折。

把规则、计算出的哈希值和角色名单写入新配置 `configs/protocol_v1.yaml`。该文件还要记录：视角（front）、词表文件路径、划分文件路径、交叉验证分组、D5 的 test 使用规则、D7 的种子政策、D8 的身份限制。另外写一个可重复运行的脚本，重新计算并校验角色结果。

### 步骤 2：词表

- V1：现有 47 类，类别 ID 取自 `data/processed/development_pool_v2_20261111/frames.json`。
- V2：V1 加 153 个新类，共 200 类。沿用 `next_development_batch.yaml` 的 `sha256_rank_v1` 规则：候选为十人正面序列均完整的类别，排除 V1，选择种子 `20261130`，按排序取前 153 个，不跳过、不按词义或质量换词。

把 V1、V2 分别写成清单文件（类别 ID、`gloss.csv` 中的中文词、各人员的序列帧数），放在 `data/splits/protocol_v1/` 下。

### 步骤 3：下载

只下载正面图片，范围是：V1 的 47 类 × Participant_04–10，加上 V2 新增的 153 类 × 全部 10 人。新数据写入新目录，例如 `data/processed/protocol_v1_frames_20261130/`，不覆盖任何已有文件，`data/raw/` 保持只读。每张图片都要通过 SHA-256、CRC 和 256×256 RGB 解码校验，并保留文件 ID、成员路径和帧号来源。

预计约 1,860 条新序列、3 万帧、200 MB 左右。

**test 人员的保护要求**：对 test 人员不生成审核页、拼图、GIF、叠加图，也不做任何人工或助手的目视检查。只允许自动校验和汇总统计。

### 步骤 4：关键点提取

新建配置（复制 `development_landmarks_20261111.yaml`，修改 `run_id`、输出目录、期望人员、类别、序列和帧数），模型文件、阈值、IMAGE 模式和左右手分配参数保持完全不变。

对 V2 全部 200 类 × 10 人（共 2,000 条序列）输出一个统一的特征版本。验证内容：

- 原有 141 条序列的原始数组与 `data/processed/development_landmarks_20261111/` 逐值一致；
- 数组形状、dtype、NaN 与 mask 一致性、帧序、坐标范围都正确；
- 记录总耗时。

质量统计（双手、单手、零手帧数，最长连续缺失帧数等）按 train、val、test 角色分别汇总。test 只给汇总数字，不列逐序列明细，也不出图。

### 步骤 5：划分清单

为 V1 和 V2 分别生成 `train.csv`、`val.csv`、`test.csv` 和交叉验证分组文件，放在 `data/splits/protocol_v1/` 下。每行一条序列，字段至少包括：序列 ID、参与者、类别 ID、中文词、帧数、特征文件中的定位信息。

新增 `tests/test_protocol_splits.py`，自动断言：

- 三组人员两两交集为空；
- test 人员不在任何交叉验证折里；
- 每个类别在 train、val、test 中都有序列；
- 没有重复序列；
- 清单与特征文件一一对应；
- `LandmarkSequenceDataset` 能从这些清单加载全部序列，并通过批次拼接检查。

运行全部测试，确保都通过。

### 步骤 6：文档

更新以下文件：

- `docs/experiment_log.md`：追加一条完整记录；
- `docs/research_plan.md`：Stage 0 状态与执行记录；
- `README.md`：当前状态段落；
- `data/splits/README.md`：说明正式划分已建立及其规则。

`docs/project_roadmap.md` 中 M1 的状态标为完成（只改状态，不改决策）。

## 3. 禁止事项

- 不训练、不调参、不报告任何准确率。
- 不改动 D1–D8；如认为某条决策不可行，停止并报告。
- 不覆盖 `data/raw/` 或任何已有的处理结果和历史配置。
- 不下载侧面图片，不整包下载 ZIP。
- 不查看 test 人员图片，不为其生成可视化。
- 不做与本任务无关的重构。

## 4. 停止条件（遇到即停止并在报告中说明）

- 某个选中的类别在某人员处缺少正面序列或帧号不连续；
- 预计下载量超过 1 GB，或新帧数超过 60,000；
- 原有 141 条特征无法逐值复现；
- 网络持续失败，重试上限用尽。

## 5. 完成报告

写入 `docs/handoff/reports/P01_report.md`，包括：

1. 修改和新增的文件清单。
2. 实际角色名单（train/val/test 和 4 个交叉验证折）及对应哈希值。
3. V2 新增的 153 类列表（类别 ID 与中文词）。
4. 下载与校验统计（序列数、帧数、字节数、失败与重试次数）。
5. 提取耗时，以及按角色汇总的质量统计。
6. 运行过的验证命令及结果（测试数量、通过情况）。
7. 做出的假设、遇到的问题、偏离提示词之处。
8. 剩余风险。

报告保持事实性，不写未运行的结果。
