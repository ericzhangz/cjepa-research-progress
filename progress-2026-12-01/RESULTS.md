# PRBD 实测与核对记录

## PushT 与原生接口

在 PushT 的两条公开前缀上，零 gain 的 CLS 和投影表征与原宿主逐元素相同。设定的非零 gain 下，投影表征最大绝对变化为 0.04854655，经原生预测器返回 gain 的梯度范数为 0.00258611。这一核验没有优化器更新。[原生接收核验](runs/prbd_lewm_tension_20261130/native_visual_receive_check.json)

早期 144 步联合学习和后续全轨迹适配的结果分别归档。全后缀开发面板的原冻结宿主 MSE 为 1.12182345。同一物理优先适配底座的零准备和完整接收为 0.99112317、0.99626432。任务优先组对应为 1.00231051、1.02274368。固定候选面板有四个根，每根 32 个已实走候选，终局和累计成功均为 0/128。这批样本中，漏选成功候选的比率无分母。[144 步记录](runs/prbd_lewm_tension_20261130/s_joint_training.jsonl) · [物理优先汇总](runs/prbd_lewm_tension_20261130/sequence_joint/physical_priority/final_summary.json) · [任务优先汇总](runs/prbd_lewm_tension_20261130/sequence_joint/task_priority/final_summary.json) · [逐根选择](runs/prbd_lewm_tension_20261130/sequence_joint/candidate_readout/rows.json)

## Visual AntMaze 离线接收

18 次更新使用 6 条公开训练轨迹和 32 个声明目标。开发面板为 2 条物理轨迹、192 条预测记录。完整接收与零准备共用最终预测器及任务评分器。

| 对照 | 累计成功 Brier ↓ | 23 块预测 MSE ↓ |
|---|---:|---:|
| 同适配底座零准备 | 0.10647564 | 0.60638039 |
| 完整接收 | 0.10646805 | 0.60796950 |

查询时完整重放相同原始事实和程序，评分与流式接收逐值相同。另一次固定旧状态交换使用相同两条物理轨迹、32 个目标及 47 个读点。3,008 行上的融合表征交互 L2 均值为 0.00907324，恢复本目标旧状态相对相邻目标旧状态的当前视觉 Brier 改善为 6.37292×10⁻⁷。两个比较使用的干预不同。[逐根预测](runs/prbd_lewm_tension_20261130/ant_activity/extension_learning/factual_rows.jsonl) · [逐笔交互](runs/prbd_lewm_tension_20261130/ant_activity/arrival_interaction_rows.jsonl)

在其中 raw10 的 64 个回合—目标组合里，23 个实走动作块的预测结束于 raw125，任务结算截止 raw350。raw125 前含该步有 0 项首次命中。全程 3 项首次命中均来自回合 48，步号为 130、290、295。该组的结算标签来自记录中的单一实走动作。[逐笔时间和标签](runs/prbd_lewm_tension_20261130/ant_activity/arrival_interaction_rows.jsonl)

修正 reset 边界后的原目标首达读出覆盖 4 个开发回合、60 个读点。完整接收与零准备的平均 Brier 分别为 0.10072595 和 0.10074377。前者相对后者的改善分为此前已到达概率分量 1.70358×10⁻⁵ 和随后续行分量 7.91865×10⁻⁷。按训练记录构造的时钟常数 Brier 为 0.02106481。[首达逐项汇总](runs/prbd_lewm_tension_20261130/ant_activity/original_goal_data/first_arrival_learning/summary.json) · [评分分量](runs/prbd_lewm_tension_20261130/ant_activity/original_goal_data/first_arrival_learning/risk_components.jsonl)

## 官方 Ant 任务本地子集

| 评分 | 任务与完整率 | 成功 | 执行量 |
|---|---|---|---|
| 原生 last2 | 任务 0、1。完整接收和零准备各完成两次 | 两臂各 0/2 | 四次合计 1,400 控制、280 笔接收记录、148 次重规划 |
| 修正后的首达头 | 任务 2 完整接收完成，零准备在 242 步时因内存停止。任务 3 无运行 | 完整接收 0/1。零准备的已观察前缀无成功 | 合计 592 控制、118 笔接收记录、62 次查询 |

原生 last2 组使用每次 16 候选、5 次动作梯度迭代，学习任务头调用 0 次。首达组的任务 2 完整接收实际调用首达头 259 次，零准备停止前调用 175 次。各组运行使用不同的实际评分。[原生 last2 结果](runs/prbd_lewm_tension_20261130/ant_activity/receiver_deployment/result.json) · [首达组部分结果核查](runs/prbd_lewm_tension_20261130/ant_activity/original_goal_data/first_arrival_deployment/partial_verification.json)

原生 last2 两项任务的两臂共享已执行的前 10 个控制，记录的 XY 逐步相同。按相同求解器初始化对齐第二次规划的初始候选，两组任务各 16 个分数均有变化，各 120 对比较均有 0 对排序翻转。档案保存了分数，候选身份按求解器初始化与索引对齐。各臂独立优化动作后，第 11 个实际控制开始不同。[核验记录](runs/prbd_lewm_tension_20261130/ant_activity/receiver_deployment/verification.json) · [逐项复算](SUMMARY.json)

## 发布核验

从发布目录运行四个 CPU 软件测试模块，覆盖多目标加载、匹配规划、成对接收归因及同一截止评分。核心表格可用 `python recompute_summary.py` 从留存记录重建。本次发布未产生新模型实测。反证后修订、过时准备的解除，以及提前接收相对等资源晚读的长程任务优势均无正式验证结果。[发布核验](PUBLICATION_CHECKS.json)
