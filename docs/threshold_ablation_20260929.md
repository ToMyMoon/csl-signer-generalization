# 手部检测门槛对照（2026-09-29）

结论：本轮不采用 0.3 门槛，保留原配置 0.5。这是开发侧提取诊断，不是识别实验，也没有证明所有关键点可用。

## 设置与改动

沿用 9 个完整序列的 159 帧、3 位开发手语者、模型文件、IMAGE/CPU 模式、seed 42、身体检测与左右分配规则。仅把手部检测门槛由 0.5 降至 0.3，手部 presence 门槛仍为 0.5。所有正式划分、训练基线均未新增或改变。

- `scripts/extract_landmarks.py`：增加可单独配置的 `hand_detection_confidence`；缺省沿用旧配置，记录提取代码散列。
- `configs/sequence_hand_threshold_20260929.yaml`：独立实验配置及新产物目录。
- `scripts/compare_landmark_runs.py`：核对来源、模型、环境、非实验配置和数组不变量，输出逐帧差异与三列对照图。同数量检测按最佳排列比较，避免把槽位重排当作左右变化；该排列不是人工身份真值。
- `scripts/audit_manual_identity.py`：仅对原检查包的明确身份核对原分配；验证图片散列与检查包标识。排除“主要左手”、未知及不存在的检测，不把旧槽位标签套到新提取结果上。

## 实测结果

| 项目 | 原门槛 0.5 | 新门槛 0.3 |
| --- | ---: | ---: |
| 双手输出帧 | 100 | 99 |
| 单手输出帧 | 54 | 53 |
| 零手输出帧 | 5 | 7 |
| 双侧分配帧 | 99 | 98 |
| 左侧分配帧 | 138 | 136 |
| 右侧分配帧 | 105 | 104 |
| 歧义拒绝帧 | 10 | 10 |

逐帧数量变化：2 帧由单手变双手，3 帧由双手变单手，2 帧由单手变零手。原先 5 张零手帧全部仍为零手。数量减少不自动等于准确率下降：其中可能包含消除错误输出，但本轮没有足够坐标真值来判定。

目视检查全部 7 张数量变化帧，以及人工明确指出错误的第 3–5 张：新增两只手均在自然下垂帧（row 142、158）；第 3–5 张（row 30–32）的手指连线仍有原有异常，未见明显修复。第 1 张（row 27）由单手变零手，不能称为修正。目视结论属于助手定性检查，没有伪装成新的用户确认。

原手部连线与安装版本 MediaPipe 的手指链一致；掌部使用 0–5，库默认为 1–5。这是画法差异，尚不能归因于用户指出的错误；本轮未修改画法，且掌部差异不能解释中指链弯曲。模糊、遮挡与错误预测点仍是需研究的因素。

对人工记录中 25 个明确的原检测身份：原规则接受的 17 个均与用户一致，其余 8 个拒绝分配。没有观察到已接受结果反向，但不代表总体左右准确率为 100%；样本是定向挑选的，同一序列帧相关，且部分手形评价仍是倾向性判断。

## 验证与重现

下列命令已执行成功，Python 使用项目 `.venv`。产物目录禁止覆盖；重跑提取或比较须选择新目录，人工身份报告也拒绝覆盖。

```powershell
.\.venv\Scripts\python.exe scripts/extract_landmarks.py --config configs/sequence_hand_threshold_20260929.yaml
.\.venv\Scripts\python.exe scripts/analyze_sequences.py --config configs/sequence_hand_threshold_20260929.yaml
.\.venv\Scripts\python.exe scripts/compare_landmark_runs.py --reference data/processed/sequence_audit_20260927 --candidate data/processed/sequence_hand_threshold_20260929 --output outputs/figures/threshold_comparison_20260929
.\.venv\Scripts\python.exe scripts/audit_manual_identity.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

11 项测试通过；真实产物核验通过：来源一致、原图散列前后不变、模型/依赖/清单一致、非实验配置一致、身体数组完全相同、数组形状和类型一致、缺失槽为 NaN、usable 点有限且图像坐标在范围内。未实现的语义区域与正式 signer 划分不在本轮验证范围。

提取与分配产物在 `data/processed/sequence_hand_threshold_20260929/`；差异报告和图在 `outputs/figures/threshold_comparison_20260929/`；人工身份核对在 `data/processed/manual_identity_audit_20260929.json`。未对逐点准确率、泛化或识别性能作结论。

## 下一项实验

保持原门槛，单独测试依据身体手腕定位的局部手区裁剪，再映射回原图坐标；固定裁剪规则，不按人工答案逐图调参数。先在当前开发序列验证坐标回映、缺失处理及原本正确样本是否退化，之后再决定是否采用。此实验尚未实现或运行。低分辨率图片的插值放大不会恢复真实细节，不能预设有效。
