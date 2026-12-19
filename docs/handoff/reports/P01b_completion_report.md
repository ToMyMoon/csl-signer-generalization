# P01b 恢复验收记录

2026-12-01，M1 验收通过。NationalCSL-DP v3 的冻结数据覆盖十个参与者编号、200 类、2,000 条序列和 32,812 张正面帧。V1 与 V2 共用一个关键点版本。

## 1 产物与文件

- 统一帧清单为 `data/processed/protocol_v1_frames_20261130/frames.json`。第 10 包的续传审计在该目录的 `imports_run7/` 下。实际图片和前九包的审计在 `imports_run4/`。
- 统一特征目录为 `data/processed/protocol_v1_features_20261130/`，包含原始数组 `landmarks.npz`、分配数组 `assigned_hands.npz`、来源和行号 `records.json`、配置与角色统计。
- V1、V2 各发布 `train.csv`、`val.csv`、`test.csv`、`cv_groups.csv`。入口及列说明见 [划分说明](../../../data/splits/README.md)。
- 运行验证记录在 `outputs/protocol_v1_20261130_run7/`。下载、提取、划分脚本与测试的改动清单见 [恢复运行记录](P01b_resume_report.md)。本次沿用这些实现，并同步了 README、划分说明、研究计划、实验记录和 roadmap 的 M1 状态。

## 2 参与者角色与交叉验证

train 为 01／02／03／04／05／09，val 为 10／08，test 为 07／06。三组按归档参与者编号互斥。四折验证对依次为 05／01、08／03、04／09、10／02，test 两人均在四折之外。角色哈希及顺序直接沿用 [P01 第 2 节](P01_report.md#2-已冻结人员角色与哈希)。

## 3 词表与实测划分

V1 为 47 类，V2 为 200 类。新增 153 类的 ID、中文词及冻结顺序见 [P01 第 3 节](P01_report.md#3-v1-与-v2-词表)。下表由已发布清单实际加载和拼批后统计。

| 词表 | train 序列／帧 | val 序列／帧 | test 序列／帧 |
| --- | ---: | ---: | ---: |
| V1 | 282／4,654 | 94／1,441 | 94／1,402 |
| V2 | 1,200／20,233 | 400／6,308 | 400／6,271 |

## 4 下载与统一帧校验

实际解释器为 `.\.venv\Scripts\python.exe`。第 10 包原入口的 16 字节请求返回 `206 bytes 0-15/1533960284`，ZIP 文件头匹配。复核原有 1,816 张并续传 1,510 张缺失帧后，此包的 3,326 帧全部通过逐图校验。续传为 201 次范围请求，验证响应 37,463,432 字节，零失败、零重试。

M1 新增 1,859 条序列、30,460 帧、198,833,187 图片字节，合并历史 2,352 帧后逐图核对 CRC、SHA-256、256×256 RGB 解码与帧序。重复图片哈希组为 0。含历史尝试的范围请求预算占用为 526,462,192 字节。完成审计的 10 包使用了 2,677 次范围请求，共验证响应 418,969,770 字节。此前运行的截断响应、连接重试与 HTTP 403 单独记于 [恢复运行记录](P01b_resume_report.md)。

## 5 关键点覆盖与历史复现

使用原关键点模型、阈值、IMAGE 模式与左右手分配规则。CPU 提取及输出检查耗时 2,834.53 秒，左右手分配与检查耗时 3.31 秒，合计 2,837.84 秒（约 47 分 18 秒）。原 141 条序列的 2,352 帧全部按原成员路径和散列对齐，14 个原始数组和 3 个分配数组逐值一致。

| 角色 | 检出双手／单手／零手帧 | 分配双手／单手／零手帧 | 左／右手最长连续缺失（帧） | 双侧均无分配最长（帧） |
| --- | ---: | ---: | ---: | ---: |
| train | 13,093／5,871／1,269 | 13,061／5,794／1,378 | 14／17 | 8 |
| val | 5,081／1,069／158 | 5,079／1,054／175 | 13／8 | 4 |
| test | 3,403／2,006／862 | 3,396／1,985／890 | 20／9 | 7 |

上述数字衡量检测和分配的输出覆盖。三组共 32,812 帧均有身体检测输出，32,811 帧的躯干锚点可用。测试图像执行自动处理，质量报告以角色汇总为粒度，提取产物中无可视化。

## 6 验证命令与结果

在项目根目录用项目虚拟环境按顺序运行：

```powershell
.\.venv\Scripts\python.exe scripts/finalize_protocol_frames.py --import-dir data/processed/protocol_v1_frames_20261130/imports_run4 --report-dir outputs/protocol_v1_20261130_run7 --replacement-audit 53410571 data/processed/protocol_v1_frames_20261130/imports_run7
.\.venv\Scripts\python.exe scripts/extract_landmarks.py --config configs/protocol_v1_landmarks_20261130.yaml
.\.venv\Scripts\python.exe scripts/analyze_sequences.py --config configs/protocol_v1_landmarks_20261130.yaml
.\.venv\Scripts\python.exe scripts/finalize_protocol_splits.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

68 项测试全部通过，包括实际数据的全量加载和拼批、行号与序列一一对应、无重复序列、各类角色覆盖和交叉验证隔离。原始数据、旧特征与冻结配置等 2,706 个历史保护文件散列一致。roadmap 的 D1–D8 冻结段落另行核对。

## 7 执行选择与诊断结论

目录采用上限为 256 KiB 的分段读取。续传只额外请求缺失图片，已有图片重新校验。先前的 403 响应带有 `awselb/2.0`，原地址随后成功返回 206。具体触发规则仍未知。

## 8 剩余限制与后续工作

参与者身份依据归档编号，真人身份尚待独立核验。每个参与者对每类只有一条序列。测试组有 890 帧缺少可分配的手部输出，后续模型输入需要按冻结缺失值策略处理。下一里程碑 M2 按 roadmap 建立评估脚本与正式参考基线，模型选择使用验证组，最终测试留至 M6。
