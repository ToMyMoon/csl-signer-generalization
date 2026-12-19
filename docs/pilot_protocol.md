# 首轮开发数据与实验协议

记录日期：2026-11-11。依据：已讨论的 v4 Proposal、`research_plan.md` 和 `AGENTS.md`。本轮首先扩大开发侧覆盖并形成训练前协议，不把候选设置称为已冻结的 benchmark。机器可读记录见 `configs/pilot_protocol.yaml`；它不是现有训练脚本的可运行配置。

## 本轮可以直接执行的范围

使用 NationalCSL-DP Figshare v3 的正面公开抽帧序列；只查看已经参与开发的 Participant_01–03，保留前三类调试数据。首批新增 12 个候选词，每人每词最多均匀抽 5 个时间位置，用于观察空间、单双手与质量。12 是本轮审核工作量，不是最终实验词数；抽样帧也不是可训练的完整序列。

| 类别 ID | 标签表中的中文词 | 此时能作出的判断 |
|---|---|---|
| 0471 | 脸 | 仅词表标签，动作位置待看图 |
| 0636 | 胸 | 同上 |
| 1167 | 口 | 同上 |
| 1314 | 耳 | 同上 |
| 1925 | 你 | 同上 |
| 1928 | 我 | 同上 |
| 1931 | 头 | 同上 |
| 2488 | 鼻 | 同上 |
| 2502 | 手 | 同上 |
| 3504 | 喝 | 同上 |
| 3545 | 手语 | 同上 |
| 4187 | 手机 | 同上 |

词义只用于挑选首批候选，不从中文词义自动生成身体区域标签。首批偏向容易检查的身体锚点和日常词，不代表已经实现空间均衡；是否覆盖中性空间、左右、运动方向及易混淆手形，要根据开发图像补充候选。不能因漏检就自动排除困难类别。

图片只导入新的 `data/processed/development_expansion_20261111/source_frames/`，保留来源文件 ID、成员路径、序列、帧号、CRC 和 SHA-256。`data/raw/` 与旧审计产物保持只读。处理结果和文件清单明确标注 development audit，不放入 `data/splits/`。

复现入口（使用未存在的新目录进行新批次）：

```powershell
.\.venv\Scripts\python.exe scripts/inspect_public_data.py --file-id 53410652 53410649 53410574 --class-id 0471 0636 1167 1314 1925 1928 1931 2488 2502 3504 3545 4187 --audit-dir data/processed/development_expansion_20261111 --sample-root data/processed/development_expansion_20261111/source_frames
.\.venv\Scripts\python.exe scripts/build_development_review.py --audit-dir data/processed/development_expansion_20261111 --output-dir outputs/development_expansion_20261111
```

## 审核清单与下一决策

逐序列检查：实际出现的身体位置、单／双手、明显遮挡模糊、准备／结束帧占比、是否存在可区分的有效动作。位置允许多值，未知保留 unknown；五帧未看到不能证明该位置不存在。人工记录和模型估计分开保存。核验候选在三位人员上的目录覆盖、序列帧号和类别映射；最终选词须再检查其他人员覆盖。

审核后决定下一批候选与需要完整导入的开发序列。连续时序训练必须取完整序列，不能把五帧概览声称为完整样本。公开图片真实时间间隔仍未知，只使用帧次序／相对序列时间，不能解释为每秒速度。

审核工具会验证全部导入图像的 SHA-256、CRC、256×256 RGB 解码，检查所选序列与清单一致、帧索引唯一以及三人候选词集合一致，然后生成原图审核页、逐序列清单与候选审核 CSV。人工判断初始留空，`decision` 标记为 pending_visual_review，文件存在不表示空间覆盖已经确认。重建时会拒绝不同内容覆盖旧产物，应使用新输出目录或另存人工审核副本。

2026-11-11 初步查看全部 12 张三人原图概览：部分五帧抽样没有显示核心动作，例如“鼻”在前两位人员的概览中未清楚呈现相应过程；多个序列有较多准备／结束帧。助手定性观察单独存于 `outputs/development_expansion_20261111/assistant_observations.json`，不是人工真值或训练标签，不能据此排除类别。为此将同一候选范围补齐到完整公开序列，再判断空间覆盖。

完整导入与审核入口：

```powershell
.\.venv\Scripts\python.exe scripts/inspect_public_data.py --file-id 53410652 53410649 53410574 --class-id 0471 0636 1167 1314 1925 1928 1931 2488 2502 3504 3545 4187 --all-frames --audit-dir data/processed/development_sequences_20261111 --sample-root data/processed/development_sequences_20261111/source_frames
.\.venv\Scripts\python.exe scripts/build_development_review.py --audit-dir data/processed/development_sequences_20261111 --output-dir outputs/development_sequences_20261111 --animate
```

完整导入使用独立目录，复用已校验的图片副本。动画读取全部已导入帧，固定 200 ms／帧供检查，不是原始录制速度，也未作跨人时间同步。审核页仍保留五帧静态概览；它与完整源清单覆盖范围必须区分。

已对 Participant_01/front/2488 的全部 10 张图另作直接目视核验：概览选择零基索引 0、2、4、7、9，而脸部附近的明显手部动作出现在未选到的 5、6 帧。记录见 `outputs/development_sequences_20261111/sampling_check.json` 和对应原图拼图。这是一个已观察到的抽样遗漏案例，不是所有类别的遗漏率，也没有据此决定正式训练的最优采样策略。

## 正式人员划分的冻结条件

Participant_01–03 不作为完全未触碰的最终测试人员。其余人员当前未分配 train/val/test 角色；不得从压缩包同名或大小猜测图片模态与人员覆盖。目录核验与开发图像审查是不同访问范围，要分别记载。

正式协议必须记录人员名单、类别清单、数据版本、同动作多视角归属与划分摘要，并验证三组人员两两互斥、序列不重复、各集合类别覆盖。按人员划分后才能生成正式 train.csv、val.csv、test.csv。模型与阈值使用训练／验证集决定，最终测试人员不参与选词看图或调参。不同人员组合的开发比较与最终保留测试要预先区分。

## 第一条表示路线与训练前决策

候选起步路线是现有的手部关键点＋有效性 mask，目的是复用已核验提取链、先跑通简单识别。它不是已证实最优输入，也不是 Gruber RGB VLE 的完整复现。手部图像作为后续独立输入对照，不能混称外观方法已有成绩。

hand-only 输入需要先写明局部原点、尺度、朝向和单双手关系的保留方式，避免整图绝对位置泄漏；身体坐标则单独成通道。存储保留 NaN 和布尔 mask；模型张量若需有限占位值必须同时携带 mask，不能把缺失当作真实零坐标或中性空间。长缺失不做默认插值。

现有身体／手部模型并没有 Gruber 的全部 dlib 脸部点，嘴、眼、下巴等区域的输入依赖仍待定义，不能直接声称复现原有 15 区域。人体归一化公式、退化尺度处理、区域定义、基线参考、时序采样和随机种子政策均需在正式训练／比较前明确记录。本轮不把审计 seed 42 自动升级成正式训练种子政策。

小样本训练必须检查前向、有限梯度、拟合趋势、checkpoint 保存／加载与独立评估。然后依项目阶段比较 hand-only、连续身体相对位置和固定语义区域；绝对坐标与普通量化用于相应消融。后续区域学习要分别比较硬固定、平滑固定、平滑可学习和加入软对称，保持输入、划分、缺失、主干及训练预算相同，记录编码维度与参数差异。

## 本轮完成标准

本轮交付首批可追溯开发图片及清单、实际导入／解码／校验统计、候选审核表、可执行的下一批选择入口和本协议。训练、冻结正式划分、声称空间覆盖充分或模型性能改善，均不属于这次数据准备的完成声明。后续以实际审核结果推进，不预填准确率或人为空间标签。

## 本轮实际完成与核验

- 首批 12 类 × 3 人 × 5 帧，180 张概览通过校验；随后将同一 36 条完整公开序列补齐为 521 帧。首次补齐过程中两次连接中断，增加有上限的连接重试后完成，失败请求同样占用流量预算，不重试访问拒绝或接受无效 Range 响应。
- 与原三类 159 帧合并，开发候选池为 15 类、45 条序列、680 个唯一源帧条目。统一帧清单：`data/processed/development_pool_20261111/frames.json`，版本与六份来源清单散列记录：同目录 `dataset_record.json`。这些不是正式 split 文件。
- 完整审核入口：原图与动作动画（本地 `outputs/development_sequences_20261111/review.html`）。包含 12 张静态概览、36 个检查动画；标签表为同目录 `candidate_review.csv`，人工观察为空；初步助手观察位于先前概览目录，不混入标签。
- 全部新增 521 帧通过 SHA-256、CRC、256×256 RGB 解码检查。合并后的 680 帧也重新核验源散列及解码，45 条序列的帧索引均连续。新增完整批未发现相同文件 SHA-256；这不等于完成所有类型的近重复检查。
- `data/raw/nationalcsl_dp_v3/` 原有 162 个文件的路径与散列完全相同，没有新增或改写源文件。校验快照在 `outputs/development_expansion_20261111/raw_before.json`，完整批核验结果在 `outputs/development_sequences_20261111/verification.json`。
- 24 项 unittest 通过，覆盖显式选类、前导零、左右视角、路径保护、连接重试上限／预算、Range 校验以及原有特征逻辑。另逐项核验审核页 48 个本地图片链接、36 个 GIF 的总检查时长及全部合并序列索引。动画解码检查不等于人工精读所有动作。
- 新候选数据尚未提取关键点、训练识别模型或建立正式人员划分。空间覆盖充分与否仍待完整动作审核；面部点依赖、最终词表、基线、归一化和训练政策未冻结。本次结果不能称作 SI 识别性能。

本轮涉及文件：`configs/pilot_protocol.yaml`、本协议、`docs/research_plan.md`、`docs/experiment_log.md`、`README.md`；新增 `scripts/build_development_review.py`、`tests/test_development_selection.py`；修改 `scripts/inspect_public_data.py`、`scripts/README.md`、`src/datasets/remote_zip.py`、`tests/test_remote_zip.py`。其余新增图像、清单与验证辅助记录均在忽略提交的 `data/processed/`、`outputs/` 中。

除前述导入／审核命令，实际验证入口为：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe outputs/development_sequences_20261111/build_pool.py
.\.venv\Scripts\python.exe outputs/development_sequences_20261111/verify_run.py
```

验证辅助程序及数据清单采用新建模式保留记录；重复运行应选用新的记录路径。下一项工作将开发侧粗覆盖估计与少量动作抽查、其余人员的目录核验并行推进。无需先给每个词精确标注身体空间，现有数据可用于小样本训练流程检查；正式 SI 比较前，必须对冻结词表补齐相关人员的完整序列并确定评估安排。具体下载触发节点见 [研究计划](research_plan.md) 的“数据扩展的触发节点”。
