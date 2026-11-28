# PRBD 代码与实测记录 · 2026-11-27

本目录发布有限响应核验、DINO 原生接续子路径、一次16步离线学习、固定输入干预、原生梯度核验和配对计分实现。源代码与本地对应文件逐字节相同；小型参数由已有检查点转换为 JSON，转换后逐元素复原一致。此次发布未运行新训练或规划实验。

## 内容与范围

| 内容 | 文件 | 已执行范围 |
|---|---|---|
| 有限模型 Q1–Q4、有理接续核验 | [代码](research_probes/prbd_observation_equivalence.py) · [结果](research_probes/results/prbd_observation_equivalence_rational_audit.json) | 已知有限核下的代数、响应坐标及接续核验；非神经模型实验 |
| DINO 接续学习 | [代码](runs/prbd_current_frame_read_20261124/response_learning.py) · [结果](runs/prbd_current_frame_read_20261124/response_learning_result.json) | 空后继事件 v=∅，2维响应，8回合拟合、8回合确认 |
| 原生约束写入 | [代码](runs/prbd_current_frame_read_20261124/response_write.py) · [数值检查](runs/prbd_current_frame_read_20261124/response_learning_solver_check.json) | 实验每次到达使用1次局部线性化 |
| 固定同一输入的旧响应干预 | [代码](runs/prbd_current_frame_read_20261124/response_audit.py) · [结果](runs/prbd_current_frame_read_20261124/response_learning_audit.json) | 固定当前事实和原生窗口，只替换 R1 的旧响应 |
| 原生梯度 | [代码](runs/prbd_current_frame_read_20261124/response_native_gradient_check.py) · [结果](runs/prbd_current_frame_read_20261124/response_native_gradient_check.json) | 1个拟合回合、2个参数坐标、2个有限差分步长 |
| 固定候选配对计分 | [代码](runs/prbd_current_frame_read_20261124/planning_pair_metrics.py) | 布尔成功标签上的数值单元检查；未运行模拟器候选评估 |

[完整计算与输入流](IMPLEMENTATION.md) · [实验数据表](RESULTS.md) · [有限核验说明](FINITE_REFERENCE.md) · [文件清单](SOURCE_FILES.json) · [JSON汇总](SUMMARY.json)

## 实测摘要

| 度量 | 数值 |
|---|---:|
| 拟合损失，更新前 | 0.26150888 |
| 拟合损失，第16次更新后 | 0.20389344 |
| 确认集固定目标区域 H1–H4 平均 MSE，裸宿主 | 0.22542153 |
| 同上，初始化接收器 | 0.67278100 |
| 同上，学习后接收器 | 0.60027974 |
| 目标至少一维超出 tanh 响应范围的接收 | 17/32 |
| 确认集写入 Jacobian 的秩 | 32次均为2 |
| 写后响应残差 L2 均值 | 0.78930925 |
| 精确兑现目标的接收 | 0/32 |

固定目标区域由公开 T 形几何选出6个视觉 patch，不是官方目标图比较。两组回合均来自宿主的公开训练 shard；确认组未用于本轮接收器拟合，不标为预训练宿主未见数据。完整非空后继事件响应族、匹配真实历史的不同未来、官方第二次规划、整回合成功率及 LeWM 迁移均没有本版实测结果。

## 发布文件与运行条件

本包包含 `.py`、`.json`、`.md`；未加入 RGB/NPZ、宿主权重或大体积预测张量。原始结果 JSON 保留了执行时的本地路径。两个 proposal 和研究日志未复制进本目录。

原实验环境为 Windows、Python 3.10.15、PyTorch 2.1.1+cu121、RTX4060 Laptop GPU。原生前向还依赖外部 DINO 源码、编码器权重、世界模型检查点、配置及两份 NPZ 数据；这些资产不在本包内。`public_assets/physical-world-release` 中仅收录被核对的宿主与数据接口源码和原许可文本，不是该外部仓库的完整副本。

已发布的小型参数见 [初始化参数](runs/prbd_current_frame_read_20261124/response_learning_initial_parameters.json) 和 [最终参数](runs/prbd_current_frame_read_20261124/response_learning_checkpoint_parameters.json)。每个张量包含 dtype、shape 和 values；原实验脚本仍按原路径读取 `.pt`，未为发布修改实验代码。

在本目录运行 `python recompute_summary.py` 可从发布的 JSON 复算摘要，不加载模型、不训练、不写入原始结果。源码中的 `--run` 是原实验入口，其检查点、数据和拒绝覆盖规则保持原样。
