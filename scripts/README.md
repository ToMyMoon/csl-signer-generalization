# 脚本导航

从仓库根目录运行。仅持有仓库时先用 `python scripts/verify_route2_complete.py` 核算最新结果。`verify_route2_results.py` 复核队友原版，`verify_shared_results.py` 复核早期 M6 与时间实验。以下训练和诊断另需本地输入。

| 任务 | 入口与参考 |
| --- | --- |
| 修正运动掩码后的 120 组对照 | `run_route2_complete.py`、`summarize_route2_complete.py`、`plot_route2_complete.py`，见[复训条件](../docs/route2_complete_results.md) |
| 跨词辨人、共同有效帧与几何干预 | `run_route2_identity.py`、`summarize_route2_identity.py`、`check_route2_identity_masks.py`、`check_route2_torso.py`、`plot_route2_identity.py`，见[诊断报告](../docs/route2_identity_results.md) |
| 目录、抽帧与人员协议 | `inspect_public_data.py`、`prepare_protocol_v1.py`、`run_protocol_download.py`、`finalize_protocol_frames.py`、`finalize_protocol_splits.py`，见 [M1 报告](../docs/handoff/reports/P01b_completion_report.md) |
| 关键点与质量 | `extract_landmarks.py`、`analyze_sequences.py`、`extract_region_face_landmarks.py`、`protocol_landmark_quality.py` |
| 开发训练与评价 | `train.py`、`cross_validate.py`、`evaluate.py`，见 [P02](../docs/handoff/reports/P02_report.md) |
| 表示实验 | `run_position_experiments.py`、`run_region_experiments.py`、`run_learnable_region_experiments.py` |
| 正式汇总与开发诊断 | `analyze_final_evaluation.py`、`probe_development_signers.py`、`analyze_region_diagnostics.py`，见[结果索引](../experiments/README.md) |
| 时间与梯度 | `train_temporal_regions.py`、`audit_temporal_gradients.py`、`check_temporal_swap.py`，见[运行顺序与依赖](../docs/temporal_regions_results.md) |

正式测试已经完成。历史任务脚本不应当作从干净副本直接执行的命令清单。

## 早期数据检查入口

`audit_sequence_inputs.py --config configs/sequence_input_audit_20261130.yaml` 读取已验收的 47 类特征，核对来源散列与清单，对完整和均匀 5／8／16／32 帧候选验证加载、有限值、逐点／时间 mask、批次补位与源帧映射。使用 `configs/temporal_review_20261130.yaml` 的助手观察片段作有限诊断，生成完整采样索引、逐序列统计和原图对照；不会据此选择正式训练采样或改变划分。先准备新输出目录及 `source_before.json` 源保护快照，具体结果与复跑约定见 `docs/sequence_input_audit_20261130.md`。

`inspect_public_data.py` 按 HTTP Range 读取固定版本 ZIP。原有 `--samples N` 选择最前面的 N 个序列；新增 `--class-id 0471 0636 ...` 显式选择正面类别，保留四位编号，缺失类别报错，不回退侧面。两种选择方式不能同时使用。`--sample-root data/processed/<run>/source_frames` 将新源图副本写入处理目录；不指定时保留旧导入行为。

`build_development_review.py --audit-dir data/processed/<run> --output-dir outputs/<run>` 核验该批源图 SHA-256、CRC 与解码，生成原图概览页和未填写的候选审核表。工具要求图像位于该审计目录的 `source_frames/` 内，开发导入不能被误作正式划分。

`plan_development_batch.py --config configs/next_development_batch.yaml` 核验全部人员目录、计算共有完整正面类别，排除已有类别后，按固定种子的 SHA-256 排序取预算内前缀。输出目录报告、每条序列清单、选中类别表及冻结的 `selection.json`。不使用词义、图像质量或识别成绩筛选类别。

`inspect_public_data.py --selection-file <selection.json> --all-frames ...` 按冻结计划导入下一批，仅允许计划中的开发人员文件 ID。开始取图前核对源元数据和远端目录散列；与 `--class-id` 互斥。使用 `--sample-root` 时必须已有固定源元数据，不向 `data/raw/` 新建或写入文件。

`finalize_development_batch.py --selection-file <selection.json> --prior-manifest <frames.json> --pool-dir data/processed/<new_pool>` 核对新增帧数、人员／类别组合、源成员唯一性、SHA-256、CRC、解码形状及完整帧序，将旧开发清单与新批合成一个新版本开发池。保留源图路径和旧池，不创建正式评估划分。实际命令与结果见 `docs/data_expansion_batch01_20261111.md`。

本轮命令、候选范围与边界见 `docs/pilot_protocol.md`。现已有下述 Stage 0 小样本训练与独立进程评估入口；正式训练协议仍未实现。不要覆盖原始数据或把开发检查统计称为泛化成绩。

`train.py --config configs/gru_overfit_sanity_20261130.yaml` 运行单层 GRU 的固定 6 类／18 条序列全批拟合、有限梯度、checkpoint 重载和 Adam 状态续训检查。`evaluate.py --config <同配置> --checkpoint <checkpoint_final.pt> --output-dir outputs/<新目录>` 在另一个进程对同一拟合样本执行 resubstitution，核对完整 logits、逐类／逐人指标和混淆矩阵；不是留出测试。它们拒绝正式基线待定模板及已存在输出目录，且核验配置／代码／输入来源。CPU 依赖在 `requirements-training-cpu.txt`，实际结果和完整命令见 `docs/gru_overfit_sanity_20261130.md`。

47 类全池特征检查使用 `configs/development_landmarks_20261111.yaml`：先运行 `extract_landmarks.py`，再运行 `analyze_sequences.py` 与 `audit_development_landmarks.py`。提取器记录输入解码、身体／手部推理与逐帧处理耗时，并可关闭全量可视化；匹配规则与历史运行相同。质量报告会检查完整开发范围、数组／mask／来源映射、历史 159 帧复现和源保护快照，并生成有数量上限的原图／原检测／左右匹配检查页及逐类、逐人、逐序列统计。外层进程计时及复跑所需的源快照说明见 `docs/development_landmark_quality_20261111.md`。运行须使用新目录，不能覆盖已有结果。
