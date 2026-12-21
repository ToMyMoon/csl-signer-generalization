# 实验索引与结果核算

[完整叙述](../docs/research_history.md) · [模型定义](../docs/representation_design.md) · [代码入口](../scripts/README.md)

## 从哪张表开始

| 范围 | 表格 | 报告 |
| --- | --- | --- |
| 修复后 120 个模型 | [识别率](results/route2_complete/accuracy.csv) · [训练记录](results/route2_complete/runs.csv) · [配对](results/route2_complete/contrasts.csv) · [混淆](results/route2_complete/confusion_sparse.csv) | [主结果](../docs/route2_complete_results.md) |
| 冻结模型诊断 | [身份读出](results/route2_identity/identity.csv) · [共同有效帧](results/route2_identity/common_mask.csv) · [干预](results/route2_identity/effects.csv) · [候选词](results/route2_identity/word_summary.csv) | [身份与几何](../docs/route2_identity_results.md) |
| 队友首轮 180 个模型，第三步已由修正版替代 | [首轮训练记录](results/route2/runs_180.csv) · [原配对](results/route2/key_contrasts.csv) | [历史报告](../docs/route2_experiments_report.md) |
| M6 固定验证、四折和独立测试 | [scores.csv](results/formal/scores.csv) · [配对区间](results/formal/contrasts.csv) · [16 张汇总混淆矩阵及错误分析](results/formal/analysis/) | [正式结果](../docs/final_results.md) |
| M6 后的归一化与身份探针 | [汇总图](../docs/figures/supplement_results.png) | [补充实验](../docs/supplement_results.md) |
| 几何变化、替换与放大 | [诊断](results/diagnosis/analysis/) · [几何放大](results/diagnosis/stress/stress.csv) | [区域诊断](../docs/region_diagnostics_results.md) |
| E6 五项处理 | [主表](results/location/report/summary.csv) · [位置检索](results/location/retrieval/summary.csv) | [位置对照](../docs/location_controls_results.md) |
| 时间窗口、梯度与互换 | [132 组运行](results/temporal/summary/runs.csv) · [11 个条件](results/temporal/summary/accuracy.csv) · [配对差值](results/temporal/summary/contrasts.csv) · [梯度](results/temporal/gradients/summary.csv) · [互换](results/temporal/swaps/summary.csv) | [时间实验](../docs/temporal_regions_results.md) |

## 如何读数

- `scores.csv` 由本地 `outputs/m6_final_20261203/summary.json` 的 `results` 提取。`fixed_val` 和 `cv` 取 `across_seed_means`，`test` 取正式三种子评估。Top-1、Top-5 和标准差为 0–1 比例。`formal/contrasts.csv` 来自同文件的 `test_contrasts`，乘 100 转为百分点。
- 正式矩阵行是真词、列是预测词。每词 2 人 × 3 种子，每行合计 6。对角和除以总和可复算 Top-1。混淆矩阵不能复算 Top-5。
- 其余 CSV 保留本地分析脚本字段。`pp` 为百分点。时间实验有 11 个条件 × 4 折 × 3 种子，单组 400 段。`reused` 指直接重用旧模型，`replayed` 指以原设置重新训练并核对参数。
- 后续诊断复用开发人员，不能把它们当成更多独立受试者。`per_signer.csv` 按编号，`per_class.csv` 按词，`word_contrasts.csv` 给出各词的净变化。
- 路线二首轮的 `all_conditions.csv` 使用百分数，修正版 `accuracy.csv` 的 Top-1 和 Top-5 使用 0–1 比例。`historical=1` 为前期 36 组参照汇总，另有 120 组新训练。每条件 4,800 次判定来自 8 人 × 200 词 × 3 种子。
- 更新至 2026-12-21。原始图像、个人照片、权重、逐帧特征与全量运行目录保留在本地。表格足够核算所列关键结果，不足以从零重建所有模型。

## 无需原始数据

在仓库根目录运行 `python scripts/verify_route2_complete.py`，从已发布表格核算修正版逐次成绩、混淆矩阵、身份探针与几何干预。`python scripts/verify_route2_results.py` 专门核算 180 组历史记录。核验通过只表示记录内部相符，不能验证运动算法本身。

从仓库根目录运行 `python scripts/verify_shared_results.py`。它核对 V1、V2 的角色、序列和帧数，验证 16 张测试矩阵、窗口汇总与主要配对。不会开始训练或申请访问测试数据。依赖资料完整时的测试方式见[测试说明](../tests/README.md)。

早期实验的分阶段说明依次见[流程检查](00_sanity_check/)、[基线](01_baseline/)、[局部手形](02_hand_only/)、[身体坐标](03_body_relative/)、[语义区域](04_semantic_regions/)。
