# 验证指南

## 只有 Git 仓库时

在仓库根目录用 Python 3.12 运行。以下三条命令只读已发布的表格与划分，不需要权重、原始数据或第三方依赖。

```sh
python scripts/verify_route2_complete.py
python scripts/verify_route2_results.py
python scripts/verify_shared_results.py
```

依次检查运动修正后的识别与身份结果、首轮历史表、M6 及时间实验。代码层面的左右手有效性、训练配置与探针分词分别见 [运动轴测试](test_motion_axes.py)、[路线二测试](test_route2_complete.py)、[身份诊断测试](test_route2_identity.py)。

若要运行核心算法测试，建议新建隔离环境。以下为 Windows PowerShell 命令，其他平台替换为对应虚拟环境的 Python 路径。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-training-cpu.txt
.\.venv\Scripts\python.exe -m unittest tests.test_hand_assignment tests.test_hand_crop tests.test_landmark_sequences tests.test_masked_gru tests.test_location_controls tests.test_temporal_regions
```

上面是历史环境的固定版本。重新绘图另需 matplotlib，历史环境使用 3.11.2。个别浏览器核验脚本还需要 Node 和本地可视化产物。安装依赖可能需要联网。

## 有历史数据与产物时

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

完整集成测试依赖实验机中的关键点、冻结清单及 Gruber 合成探针输出等。空仓库副本缺少这些文件时，不能用跳过测试或生成虚假文件来宣称已完成全量验证。2026-12-21 合入队友的实验代码后，原实验环境中 126 项测试通过。正式测试人员已评估，复核表格不需要重新打开留出入口。
