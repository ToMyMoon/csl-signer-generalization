# 手腕引导裁剪对照（2026-09-30）

本轮不以裁剪替换默认整图提取。159 帧全部运行完成；局部补回输出不足以抵消已确认正确样本的退化。没有训练识别模型或验证泛化提升。

## 固定规则与实现

只改变手部输入区域，手部 detection/presence 均为 0.5；身体始终在整图运行，模型、依赖、159 帧来源、seed 42、IMAGE/CPU 模式和左右分配规则保持一致。

使用身体 usable 肩点 11/12 的像素距离 s。取 usable 手腕 15/16 的坐标包围盒，中心为两轴最小/最大值的中点，正方形边长为 `max(32, ceil(max(x跨度,y跨度)+2*0.6*s))`。左上角向下取整。框可超出图像，Pillow 用黑色补边；未额外缩放图片。缺肩、肩宽退化、无手腕或框边长不小于图像最大边时退回整图。本批 159 帧全部使用了裁剪。

单个方框同时覆盖手腕，避免分别裁剪时重复检测同一只手。它可能保留较多背景，且手腕误差或边缘不足仍可能导致裁掉手指。本轮参数预先固定，没有逐张按答案调参。

裁剪内坐标恢复：`x=(x_crop*crop_width+x0)/image_width`，`y=(y_crop*crop_height+y0)/image_height`，`z=z_crop*crop_width/image_width`。z 仍是手腕相对模型深度，不是米制深度或身体深度。坐标不截断；现有 mask 将越界点标为不可用。没有插值缺失关键点，也没有沿用旧检测槽位的人工身份。

新增 `src/features/hand_crop.py`、`tests/test_hand_crop.py`、`configs/sequence_hand_crop_20260930.yaml`、`configs/sequence_control_20260930.yaml`；修改 `scripts/extract_landmarks.py` 支持可选裁剪及保存每帧框，修改 `scripts/compare_landmark_runs.py` 支持显式选择单因素及通用图注。默认配置仍用整图。

## 实测结果

| 统计 | 原整图 | 裁剪 |
| --- | ---: | ---: |
| 双手输出 | 100 | 95 |
| 单手输出 | 54 | 60 |
| 零手输出 | 5 | 4 |
| 双侧分配 | 99 | 94 |
| 左侧分配 | 138 | 138 |
| 右侧分配 | 105 | 102 |
| 歧义拒绝 | 10 | 9 |

原零手的 5 帧中，row 49、95、131 出现单手输出，row 122、132 仍无手；另外 row 108 从双手变零手、row 110 从单手变零手。整体 11 帧单手变双手、15 帧双手变单手。检测数量不是准确率。

助手目视检查 15 张重点图（row 27、30、31、32、49、95、122、131、132、66、115、117、154、108、110）：原第 1、3–5 张未见可靠的手形修复；第 11 张虽有输出但原图严重模糊，不能视作准确点位；第 12、14 张出现手部输出，仍需独立确认点位。已由用户确认正确的第 26、27 张（row 117、154）各损失一只手检测，第 24、25 张仍有双手输出。这些是助手定性观察，没有作为新用户标注写回。

差异与重点图：`outputs/figures/crop_comparison_20260930/`；提取和序列诊断：`data/processed/sequence_hand_crop_20260930/`。原始图片和原提取产物保持不变。

## 验证命令

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/extract_landmarks.py --config configs/sequence_hand_crop_20260930.yaml
.\.venv\Scripts\python.exe scripts/analyze_sequences.py --config configs/sequence_hand_crop_20260930.yaml
.\.venv\Scripts\python.exe scripts/compare_landmark_runs.py --reference data/processed/sequence_audit_20260927 --candidate data/processed/sequence_hand_crop_20260930 --output outputs/figures/crop_comparison_20260930 --factor hand_crop
.\.venv\Scripts\python.exe scripts/extract_landmarks.py --config configs/sequence_control_20260930.yaml
```

15 项测试通过，包含负偏移、非正方形原图坐标回映、z 比例、越界 mask、整图恒等映射、空检测、缺肩/腕回退和无效尺寸。真实产物来源/模型/依赖核验通过，身体数组完全相同，形状、类型、NaN 缺失和 usable 范围检查通过。所有输出使用新目录；复跑须另选目录。正式 signer 划分和语义区域尚未建立，不在本轮验证范围。

原配置控制复跑完成：`sequence_control_20260930` 的全部 14 个 landmark 数组与旧版本逐元素完全一致（NaN 同位视为相同），双手/单手/零手仍为 100/54/5。核验结果保存为该目录的 `control_verification.json`，支持本轮差异来自裁剪而非默认提取行为变化。

## 决策与下一步

保留整图 0.5 默认方案与歧义拒绝；裁剪仅保留为实验选项。不要继续在这 27 张上无止境调参，也不按检测数量自动拼接两套结果。下一阶段先明确小规模类别和 signer 隔离协议、扩大开发数据，再建立显式处理缺失的简单基线。精细手形可靠性仍是限制，后续手部图像表征与关键点表征需要受控比较；本次负结果不能证明研究假设成立或不成立。
