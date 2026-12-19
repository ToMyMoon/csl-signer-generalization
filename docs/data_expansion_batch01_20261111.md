# 开发数据扩展 batch01（2026-11-11）

## 目的与范围

按用户授权先核验 Participant_04–10 的公开图片 ZIP 目录，再按固定规则扩大开发词表。元数据固定为 NationalCSL-DP Figshare article 27261843 v3；使用明确的文件 ID，避免同名图片包与示例视频包混淆。

Participant_01–03 已参与开发，本批新增图像仅来自这三人。Participant_04–10 只读取 ZIP 目录元数据，不下载、查看其动作图片。目录中的人员编码不等于已独立核验真实身份，也不代表正式 train/val/test 分配。

## 预先固定的选取规则

配置：`configs/next_development_batch.yaml`，在读取新图像前写入。

1. 核验全部十人的目录：人员前缀、正面与左侧视角、四位类别 ID、正大小、重复成员、从 1 开始的连续帧号。
2. 候选类别必须在全部十人的正面目录中具有完整帧序；排除原开发池的 15 类。
3. 对每个类别计算 `SHA256(UTF8("20261111:" + 四位类别ID))`，按散列值及类别 ID 排序，取前缀。这个种子只用于选数据，不改变尚待定义的训练种子政策。
4. 最多新增 32 类，三位开发人员合计最多 2,000 帧。下一个类别超出帧预算时立即停止，不跳过它挑更短的类别，不重抽。
5. 不根据词义、空间位置猜测、检测有效率或识别成绩选择或替换类别。这是处理量受控的一批开发样本，不是最终词表，也不保证空间覆盖充分。

抽样结果及源目录散列固定在 `data/processed/signer_inventory_20261111/catalog/selection.json`。下载时重新核对源元数据和目录散列，限制为计划中的开发人员、完整正面序列。

## 可复现入口

目录获取（仅元数据）：

```powershell
.\.venv\Scripts\python.exe scripts/inspect_public_data.py --file-id 53410655 53410622 53410565 53410580 53410568 53410619 53410571 --samples 0 --audit-dir data/processed/signer_inventory_20261111 --sample-root data/processed/signer_inventory_20261111/no_image_downloads
.\.venv\Scripts\python.exe scripts/plan_development_batch.py --config configs/next_development_batch.yaml
```

完整图像导入；也可按文件 ID 分进程运行同一命令：

```powershell
.\.venv\Scripts\python.exe scripts/inspect_public_data.py --file-id 53410652 53410649 53410574 --selection-file data/processed/signer_inventory_20261111/catalog/selection.json --all-frames --audit-dir data/processed/development_random_batch01_20261111 --sample-root data/processed/development_random_batch01_20261111/source_frames
.\.venv\Scripts\python.exe scripts/finalize_development_batch.py --selection-file data/processed/signer_inventory_20261111/catalog/selection.json --prior-manifest data/processed/development_pool_20261111/frames.json --pool-dir data/processed/development_pool_v2_20261111
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

原始目录只读；新导入源图副本、清单和新版本开发池均写入 `data/processed/`。已有不同内容会拒绝覆盖。连接错误最多重试三次，请求计入每包 96 MiB 预算；访问错误不绕过。中断后可用相同命令检查已存在帧并续取，失败本身不触发重新抽词。

## 实际目录与抽样结果

已核验 10 个图片包，共 134140 条公开序列、2267997 个图片目录条目。以下图片数同时包含两个视角，只是目录计数，不是已下载量。

| 人员 | 正面完整类别 | 左侧完整类别 | 图片条目数 | 每序列帧数（最小 / 中位 / 最大） |
|---|---:|---:|---:|---|
| Participant_01 | 6707 | 6707 | 263976 | 5 / 20 / 60 |
| Participant_02 | 6707 | 6707 | 208650 | 5 / 15 / 63 |
| Participant_03 | 6707 | 6707 | 230365 | 3 / 17 / 58 |
| Participant_04 | 6707 | 6707 | 229057 | 8 / 17 / 53 |
| Participant_05 | 6707 | 6707 | 239261 | 7 / 17 / 53 |
| Participant_06 | 6707 | 6707 | 221622 | 4 / 15 / 56 |
| Participant_07 | 6707 | 6707 | 223666 | 5 / 16 / 51 |
| Participant_08 | 6707 | 6707 | 204426 | 7 / 15 / 46 |
| Participant_09 | 6707 | 6707 | 218166 | 5 / 15 / 58 |
| Participant_10 | 6707 | 6707 | 228808 | 8 / 17 / 82 |

十人的两个视角均覆盖全部 6,707 类；未发现缺类、无效帧序或重复图片路径。共有正面完整类别为 6,707，排除原有 15 类后有 6,692 个候选。达到 32 类上限，计划新增 96 序列、1,672 帧，未触发 2,000 帧上限。

选中类别按固定抽样顺序列出；中文名称仅用于查阅，不参与选取：

| 次序 | 类别 ID | 标签 | 三人合计帧数 |
|---:|---|---|---:|
| 1 | 4167 | 茴香 | 61 |
| 2 | 1446 | 坐井观天 | 69 |
| 3 | 4796 | 计算器 | 55 |
| 4 | 0185 | 蜡烛 | 52 |
| 5 | 6191 | 不符合 | 40 |
| 6 | 3237 | 伦敦 | 56 |
| 7 | 6187 | 笔芯 | 42 |
| 8 | 3852 | 回族1-1 | 52 |
| 9 | 2995 | 抛砖引玉 | 102 |
| 10 | 2021 | 囤 | 60 |
| 11 | 1912 | 煲 | 46 |
| 12 | 4409 | 感恩 | 54 |
| 13 | 6475 | 连衣裙 | 49 |
| 14 | 3352 | 娶 | 51 |
| 15 | 1297 | 水库 | 50 |
| 16 | 6049 | 安置 | 44 |
| 17 | 1049 | 木偶2-2 | 58 |
| 18 | 0554 | 博览会 | 40 |
| 19 | 4558 | 丸药 | 52 |
| 20 | 5585 | 借款 | 50 |
| 21 | 6350 | 季军 | 49 |
| 22 | 3739 | 效益 | 46 |
| 23 | 2096 | 竞争 | 54 |
| 24 | 6263 | 名誉 | 55 |
| 25 | 5183 | 调出 | 59 |
| 26 | 2811 | 否定 | 52 |
| 27 | 5695 | 任务 | 36 |
| 28 | 5451 | 八宝粥 | 49 |
| 29 | 4512 | 证明2-2 | 47 |
| 30 | 5576 | 天涯海角 | 69 |
| 31 | 5675 | 传染2-1 | 31 |
| 32 | 4692 | 瓦解 | 42 |

选择清单 SHA-256：`9b30e013cad0795c024518a7a98075b4735ae0dc762950209718b3ef92dd1e0c`。

## 实际导入与验收结果

三个开发人员下载均正常结束。本批完整导入 32 类、96 序列、1,672 帧：Participant_01 为 639 帧，Participant_02 为 526 帧，Participant_03 为 507 帧。新增源图为 10,811,974 字节；三个取图进程成功接收的范围响应合计 81,537,736 字节，包含重读目录与缓存窗口，不等于纯图片大小，也不计此前七人的目录获取。

合并旧池后，新版候选池为 **47 类、141 条完整正面序列、2,352 帧**，源图合计 15,300,983 字节。仅合并清单，不重复复制旧源图。

| 检查 | 结果 |
|---|---|
| 所选 32 类 × 三位开发人员 | 96 条完整序列，实际帧数与冻结计划的 1,672 帧一致 |
| 全池源成员与图片散列 | 源成员无重复；相同图片 SHA-256 分组为 0（仅指本地池） |
| 全池图片 | 2,352 帧 SHA-256、源目录 CRC、Pillow 完整解码及 256×256 RGB 形状检查通过 |
| 帧序 | 各序列完整、无重复索引；源文件的数值帧号与零起始清单索引逐帧对应 |
| 固定规则 | 从目录清单重算后，类别顺序、预算、停止原因及排序散列均与冻结计划一致 |
| 源保护 | 原始 162 个文件的路径与 SHA-256 均未改变；旧池记录及源图保持不变 |
| 范围隔离 | 七个非开发导入记录均选择零序列；该目录下没有图片或图片导入清单 |
| 正式划分 | `data/splits/` 仅有原说明文件 README，没有划分清单 |
| 自动测试 | `python -m unittest discover -s tests -v`：32 项通过 |

源保护附加检查最初将划分目录里的 README 误判为数据清单，已检查实际文件并修正检查条件；没有发生数据完整性失败，也没有因此更改词表或协议。按需读取没有取得完整 ZIP，因此没有声称验证整个远端压缩包的 MD5；逐帧使用源目录 CRC，并记录本地 SHA-256。

产物入口：

- `data/processed/signer_inventory_20261111/catalog/catalog.json`：十人目录统计与源散列。
- `data/processed/signer_inventory_20261111/catalog/selected_classes.csv`、`selection.json`：固定词表与下载约束。
- `data/processed/development_random_batch01_20261111/`：本批源图副本、每包目录和逐帧导入清单。
- `data/processed/development_pool_v2_20261111/frames.json`、`sequence_inventory.csv`、`dataset_record.json`：新版统一开发池。
- `outputs/development_random_batch01_20261111/verification.json`、`source_preservation.json`：图像与源保护验收。
- `outputs/development_random_batch01_20261111/provenance.json`：Python、Pillow／PyYAML 版本、配置及相关代码散列。
- `outputs/next_development_batch01_20261111/source_before.json`：执行前源文件散列快照。

## 本轮文件变更

| 文件 | 用途 |
|---|---|
| `configs/next_development_batch.yaml`（新增） | 预先固定来源、开发范围、抽样与处理预算 |
| `scripts/plan_development_batch.py`（新增） | 目录核验、共有类别计算及冻结选词 |
| `scripts/inspect_public_data.py`（修改） | 支持冻结清单、开发人员限制、远端目录散列检查和严格只读原始目录的导入模式 |
| `scripts/finalize_development_batch.py`（新增） | 实际导入验收与新版开发池清单 |
| `tests/test_batch_catalog.py`（新增） | 缺帧、重复、人员／类别／视角异常、固定选取与预算停止规则 |
| `tests/test_development_selection.py`（修改） | 限制开发人员、完整序列要求和原始目录写入保护 |
| `README.md`、`data/README.md`、`scripts/README.md`、`docs/research_plan.md`、`docs/experiment_log.md`、本文 | 更新执行状态、使用方式、结果与限制 |

## 解释边界与下一步

目录核验只证明公开包的路径、类别与帧序结构，不能证明全部图片能解码、动作标签正确、身体区域覆盖充分，或人员身份独立。图像解码与校验只针对本地实际导入的开发池进行。

本轮不运行识别训练，不产生 Top-1 等识别指标，不创建或更改正式人员划分，不改变基线、时间采样、训练种子或评价协议。公开抽帧序列完整不等于获得完整原始视频，原始时间间隔仍未知。

下一步在开发池上提取关键点与有效性 mask，估计粗身体相对位置覆盖及处理成本，并抽查失败序列；不要求逐词精确空间标注后才推进。正式基线前另行冻结人员角色、词表、时间采样与缺失处理，再对相同词表补齐训练和验证人员数据。
