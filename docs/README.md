# 研究资料导航

[回到首页](../README.md) · [按问题阅读完整历史](research_history.md) · [直接核算表格](../experiments/README.md)

文件按研究用途索引，保留历次报告的原文件名和引用。旧文档描述当时的进展，最新研究记录更新至 2026-12-21。写报告时，跨人独立测试引用 M6，后续识别与身份诊断引用开发集结果。

| 想了解什么 | 推荐阅读 |
| --- | --- |
| 先读本轮研究设计 | [路线二决策过程](research_history.md#路线二) · [研究计划](research_plan.md) · [按日实验日志](experiment_log.md) |
| 从六成到七成，提升来自哪里 | [修正后的 120 组对照](route2_complete_results.md) · [180 组首轮历史记录](route2_experiments_report.md) |
| 识别器还能辨认手语者吗 | [跨词探针、共同有效帧、几何干预与候选词](route2_identity_results.md) · [数据表及验证](../experiments/README.md) |
| 为什么选题、开题时有哪些假设 | [研究概述](手语识别项目研究概述.md) · [专题综述](literature_review.md) · [文献核验范围](literature_notes.md) |
| 我们与已有方法有什么区别 | [相邻方法对照](learnable_region_related_work.md) · [Gruber 公开实现](gruber_location_code_reading.md) · [表示公式](representation_design.md) |
| 哪些早期尝试失败了 | [数据](data_audit.md) · [关键点](landmark_audit.md) · [序列](sequence_audit.md) · [人工核验](manual_review.md) · [阈值](threshold_ablation_20260929.md) · [裁剪](crop_ablation_20260930.md) |
| 如何从三人走到十人 | [先导池](pilot_protocol.md) · [扩词](data_expansion_batch01_20261111.md) · [质量与耗时](development_landmark_quality_20261111.md) · [时间采样](sequence_input_audit_20261130.md) · [小样本拟合](gru_overfit_sanity_20261130.md) |
| 正式实验怎样复核 | [路线图](project_roadmap.md) · [里程碑验收报告](handoff/reports/) · [独立留出结果](final_results.md) |
| 为什么学习区域没有稳定超过固定区域 | [归一化与身份](supplement_results.md) · [位置替换与几何干预](region_diagnostics_results.md) · [四词逐帧检查](face_frame_review.md) |
| 位置和时间怎么互相影响 | [位置控制方案](location_controls_protocol.md) · [结果](location_controls_results.md) · [时间与梯度协议](temporal_regions_protocol.md) · [结果](temporal_regions_results.md) |
| 找原实验顺序和待办 | [实验日志](experiment_log.md) · [研究计划](research_plan.md) · [历史任务与报告](handoff/) |

## 三个容易混淆的词

- **验证**包含固定 08、10 的验证，以及 8 人四折开发验证。二者共享人员。
- **独立测试**是 M6 在 06、07 上的一次冻结评估。后续开发结果没有独立测试数字。
- **位置命中**是选定帧的目标区域是否取得最高分。它与整词识别、位置检索各自有不同分母。

`handoff/` 中的任务说明保留历史计划，实际完成情况看 `handoff/reports/`。`figures/` 仅收录聚合图表。标有“本地”的页面、帧图、权重、运行目录不在仓库内。
