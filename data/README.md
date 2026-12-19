# NationalCSL-DP v3 数据与划分

[Figshare 数据源](https://figshare.com/articles/media/NationalCSL-DP/27261843/3) · [数据论文](https://www.nature.com/articles/s41597-025-04986-x) · [下载与特征验收](../docs/handoff/reports/P01b_completion_report.md)

使用公开正面 256×256 RGB 图片序列，编号按作者归档。核验了 10 人各 6,707 类的双视角目录，实际实验只用 V2 中的 200 个词，V1 的 47 类包含在其中。只选择正面，不下载侧面，不把目录核验数算作实际训练量。

| 路径 | 约定 |
| --- | --- |
| [splits/protocol_v1](splits/protocol_v1/) | 已提交词表、序列标识、人员分组与帧数。保留类别编号前导零。`feature_dir` 为本地派生数据相对路径 |
| `raw/` | 只读历史源文件。该目录内的早期说明有时间局限，以本页和实际协议为准 |
| `processed/` | 本地导入的源图副本、抽取的关键点、掩码和版本化清单，不随 Git 分发 |
| `../outputs/` | 本地模型、完整预测、检查点、叠加图与审核页面，不随 Git 分发 |

## 数据与训练边界

1. 先用 [Python 标准库核验脚本](../scripts/verify_shared_results.py) 检查已有元数据。涉及数据时按来源条款取得公开材料，保留数据集署名。仅查看项目和讨论建议无需下载。
2. 数据来源、版本及早期先导池依赖见[初次审计](../docs/data_audit.md)、[开发池](../docs/pilot_protocol.md)、[扩词规则](../docs/data_expansion_batch01_20261111.md)和 [P01 协议](../docs/handoff/P01_protocol_and_data.md)。历史下载曾发生 403 和断流，复查 [P01b 恢复记录](../docs/handoff/reports/P01b_resume_report.md)。
3. 对已校验数据保留 ID、ZIP 成员路径、CRC、SHA-256、帧序与版本。逐点缺失保存 NaN 和布尔掩码，张量输入副本填零并附掩码。真实缺手帧和时间补位分开处理。
4. 冻结训练特征位于本地 `processed/protocol_v1_features_20261130/`，脸锚点位于 `processed/protocol_v1_face_landmarks_20261203/`。重新提取应使用独立新目录和配置。不要覆盖旧版或修改原始图像。
5. [人员协议](../configs/protocol_v1.yaml)将 06、07 固定为独立测试；M6 已使用。新增分析仅用开发人员，禁止跨人划分退化成随机样本划分。

项目提供可复查的代码和统计结果。Git 仓库本身不包含早期源图与下载缓存，不能直接一条命令复原整套训练环境。
