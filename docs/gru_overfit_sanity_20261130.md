# GRU 小样本训练与保存恢复检查（2026-11-30）

## 结果与适用范围

已在预先固定的 6 类、18 条开发序列上完成一次小样本过拟合检查。训练、梯度、checkpoint 保存／重新加载、优化器续训和独立进程评估全部通过。此结果表明当前输入与训练流程可以工作，不是留出识别或 signer-independent 泛化成绩。正式 SLR 基线尚未选定或复现，`configs/baseline.yaml` 保持待定。

| 检查 | 实测结果 |
|---|---|
| 初始 → 最终拟合交叉熵 | 1.80750823 → 0.00024012 |
| 拟合样本 Top-1／Top-5 | 100.0%／100.0%，18 条相同拟合样本 |
| 梯度与参数 | 连续训练 500 步、恢复后重放 250 步均有限；初始梯度非零 |
| 最终模型重新加载 | logits 逐值一致，最大差值 0 |
| 第 250 轮恢复模型和 Adam 后继续训练 | 最终全部参数和 logits 逐值一致，最大 logits 差值 0 |
| 独立 Python 进程加载评估 | logits／目标／样本顺序完全一致，最大差值 0 |
| 自动测试 | 54 项通过，依赖检查无冲突 |
| 源保护 | 原始数据、完整开发池、历史特征、已有配置与划分目录内容保持不变 |

## 数据与工程模型定义

配置为 `configs/gru_overfit_sanity_20261130.yaml`，在训练前固定。按四位类别编号排序取最前 6 类，未按识别效果或检测质量挑选：

| ID | 标签 | 拟合序列数 |
|---|---|---:|
| 0000 | 利用1-2 | 3 |
| 0001 | 孔雀 | 3 |
| 0002 | 差点儿2-2 | 3 |
| 0185 | 蜡烛 | 3 |
| 0471 | 脸 | 3 |
| 0554 | 博览会 | 3 |

三位人员均为既有开发人员 Participant_01–03，共 18 条完整正面序列、302 个公开抽帧。输入批形状为 `[18,24,2,21,3]`；实际帧 302、时间补位 130。它们不是完整原始视频，真实时间间隔未知。

- 输入仅为两手图像相对 xyz（126 维）与逐点有效性 mask（42 维），合计每帧 168 维。缺失坐标副本置零并附 mask，源 NaN／mask 不改；不插值。
- 身体模型只用于既有的左右手匹配预处理，身体坐标不进入该分类器。没有身体归一化、手部外观或语义区域分支；当前关键点仍含绝对图像位置，不能称为已去除位置的纯手形表征。
- 单层单向 GRU，隐藏维度 64，真实帧输出平均池化后接 6 类线性头，共 **45,318** 个可训练参数。逐点 mask 屏蔽不可用坐标，变长打包排除时间补位。真实缺失手帧仍保留为真实时间步。
- 采用全体拟合样本构成一个固定顺序 batch，CPU 单线程、种子 42、确定性运算，Adam 学习率 0.01、weight decay 0、梯度范数裁剪 5，固定 500 轮、无 dropout／增强／学习率调度。不按中间拟合成绩停止或选最优模型。
- 模型依据为通用 [GRU](https://docs.pytorch.org/docs/2.14/generated/torch.nn.GRU.html) 和 [变长打包接口](https://docs.pytorch.org/docs/2.14/generated/torch.nn.utils.rnn.pack_padded_sequence.html)，原始循环单元背景见 [Cho 等 2014](https://arxiv.org/abs/1406.1078)。这是工程 sanity-check 参考模型，不是复现 Gruber 系统或确认方法创新。

拟合人员集合为 01–03，验证／测试人员集合均为空，三组交集检查通过，但这不是一个有非空留出集合的正式 SI 评价协议。独立评估的“独立”指另一个程序进程重新读取 checkpoint；评估样本与拟合样本完全相同，属于 resubstitution。没有把原拟合样本冒称测试集，也未把任何已参与开发的人员指定为未触碰最终测试人员。

## 训练过程与拟合指标

| 轮次 | 拟合交叉熵 | 拟合 Top-1 |
|---:|---:|---:|
| 0 | 1.80750823 | 11.1% |
| 25 | 0.48998302 | 88.9% |
| 50 | 0.03137764 | 100.0% |
| 100 | 0.00287116 | 100.0% |
| 250 | 0.00067285 | 100.0% |
| 500 | 0.00024012 | 100.0% |

验收门槛在配置中预先设定：最终 loss 小于初始的 10%，拟合 Top-1 为 100%，梯度有限、重新加载和续训逐值一致。实际全部通过；没有基于当前成绩调整参数或更换样本。训练日志保存所有每 25 轮的观测值，不能把重复查看拟合成绩理解为验证集模型选择。

各类均为 3/3 拟合正确；各开发人员均为 6/6 拟合正确。下表为相同拟合样本的混淆矩阵，行是真实类别、列为预测类别：

| true / predicted | 0000 | 0001 | 0002 | 0185 | 0471 | 0554 |
|---|---|---|---|---|---|---|
| 0000 | 3 | 0 | 0 | 0 | 0 | 0 |
| 0001 | 0 | 3 | 0 | 0 | 0 | 0 |
| 0002 | 0 | 0 | 3 | 0 | 0 | 0 |
| 0185 | 0 | 0 | 0 | 3 | 0 | 0 |
| 0471 | 0 | 0 | 0 | 0 | 3 | 0 |
| 0554 | 0 | 0 | 0 | 0 | 0 | 3 |

这些指标仅证明模型能记住本次少量样本，不支持方法改进、跨人员泛化、关键点准确率或研究假设成立的结论。所有样本的类别、人员、预测及 Top-5 已保存在 `independent_eval/predictions.json`，逐类／逐人和混淆矩阵在 `metrics.json`。

## 耗时与环境

本机 CPU 单线程，Python 3.12.14、PyTorch 2.14.1+cpu、NumPy 2.5.3。500 轮主训练约 **16.84 秒**；从第 250 轮恢复重放约 **8.13 秒**。脚本内完成拟合、保存与两类恢复检查约 26.59 秒，不含 Python 导入和安装时间。独立评估脚本内约 6.81 秒。

这是本轮小批量工程耗时，不是正式训练吞吐量或 GPU 性能。项目虚拟环境新增 PyTorch CPU 及其依赖，原有依赖包版本未改变；`pip check` 通过。固定安装入口是 `requirements-training-cpu.txt`，来源核对 [PyTorch 官方历史版本安装页](https://pytorch.org/get-started/previous-versions/)。解析后的完整包版本、官方安装报告和下载校验信息在 `outputs/training_bootstrap_20261130/`。

## 产物与可复现命令

新增实现：

- `src/models/masked_gru.py`：单层 GRU、逐点 mask、打包变长序列与真实时间步平均池化。
- `src/training/sanity.py`：限定开发用途、固定样本规则、人员角色检查、训练／推理及分类指标。
- `scripts/train.py`、`scripts/evaluate.py`：配置驱动拟合与独立进程评估入口；当前仅支持声明的 overfit sanity 场景，不是正式全量训练入口。
- `configs/gru_overfit_sanity_20261130.yaml`、`requirements-training-cpu.txt`、`tests/test_masked_gru.py`。

结果目录 `outputs/gru_overfit_sanity_20261130/`：

- `selection.json`、原字节配置副本 `config.yaml`：完整样本、类别、人员用途与输入版本。
- `checkpoint_mid.pt`、`checkpoint_final.pt`：模型、优化器、轮次、Torch 随机状态、配置与代码／数据散列。
- `history.csv`、`training_metrics.json`、`summary.json`、`fitting_logits.npz`：主训练与恢复实测结果。
- `independent_eval/`：另一个 Python 进程的完整评估结果。主训练摘要中的独立评估 pending 指写入当时状态，后续结果以该目录及最终验收为准。
- `source_before.json`：运行前源保护快照；程序内逐项复查散列和原始文件集合。

实际命令：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-training-cpu.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/train.py --config configs/gru_overfit_sanity_20261130.yaml
.\.venv\Scripts\python.exe scripts/evaluate.py --config configs/gru_overfit_sanity_20261130.yaml --checkpoint outputs/gru_overfit_sanity_20261130/checkpoint_final.pt --output-dir outputs/gru_overfit_sanity_20261130/independent_eval
```

项目原有 `requirements.txt` 保持不变，新环境须先安装它再安装 CPU 训练依赖。复跑时复制配置，设新 `run_id`／`output_dir`；训练与评估输出都拒绝覆盖已有目录。源保护快照由训练入口在新目录自动建立。checkpoint 与当前配置／代码／输入散列不符时，独立评估拒绝继续。CPU 运行设置不保证跨版本、跨设备位级一致；本轮恢复结论只对应已记录环境。

## 下一步

训练输入、拟合、保存、恢复和独立进程评估已通过本轮检查。下一步需要明确正式参考基线、首轮词表、非空且人员隔离的训练／验证／测试协议，再补齐相应人员的相同正面词表数据并运行正式基线。原 01–03 的开发身份限制继续保留，当前拟合分数不能代替这些步骤。
