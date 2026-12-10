# cJEPA · 2026 年 12 月 9 日研究进展

本版交接分段连续的联合预测动力学、AntMaze 六臂真实回放，以及 PushT 和 FourRoom 的训练前置数据。**完整同化改变了候选相对排序，但在本轮 AntMaze 冷启动中增加了真实选错。** 同一方法的活动梯度已接通，联合动力学尚无训练后的任务成绩。

## 核心思想与代码

每个物理转移从本次物理预测初始化新的终点槽 \(v\)，仅 \(u\) 跨转移接续。真实观察钳位 \(v\)，自由预测和同化沿同一平方相容能量推进。\(P(u;z,a)\) 在固定 \(u,z,a\) 下与目标无关，目标通过内部提议 \(M(u;z,a,g)\) 组织演化。\(D^\star\) 使用相同步数、无新证据反事实下的第二次 Jacobian，隔离第一笔证据额外改变第二次读取的那一项。 [公式与训练信用](research/PRBD_CURRENT_METHOD_20261203.md) · [联合动力学](general_jepa/stateful_jepa.py#L129) · [实走候选损失](general_jepa/activity_completion.py)

## 真实结果

| 评估 | 结果 |
| --- | --- |
| AntMaze 目标隔离 | 固定状态换接收目标时，物理读出与显式净写入的逐元素最大差均为 0.0。 |
| AntMaze 固定菜单 | 四个开发源、122 个未结算菜单。56 个成败有差菜单上，B 单次写入 21/56，C 完整同化 16/56，\(D^\star\) 20/56。C 对 B 为 0 胜 5 负，对 \(D^\star\) 为 0 胜 4 负。 |
| AntMaze 原生继承单段归因 | 同一 raw45→50 转移，新增输入结构、带入真实准备态、本段自由演化的融合 RMS 分别为 0.017712、0.010717、0.000672。 |
| AntMaze 训练入口与活动梯度 | 一个八候选、60 块的拟合菜单，0 次优化器更新。分数梯度与解析式一致，局部 JVP/VJP 相对误差约 \(1.95\times10^{-7}\)，正式训练入口与核验的分数和活动参数梯度复算差为 0.0。早期状态梯度较大，稳定性仍待验证。 |
| PushT 三帧蒸馏 | 64 步，128 拟合源、32 开发源。五块均方教师差 0.26223→0.10424，真实后继均方误差 0.86154→0.86527，正常闭环非劣尚未确认。 |
| PushT 真实续行 | 36 菜单、288 条续行。名义、持续衰减和换轴分别首达 35/96、22/96、32/96，raw50 末态全失败。 |
| FourRoom 真实续行 | 32 菜单、256 条续行。留出冷启动换轴为 1/4，发布版为 3/4。持续 0.8× 多数根没有成功候选。 |

AntMaze 的联合演化回放使用同根同动作且真实锚点相同的候选，四源评估属于固定控制带。PushT 蒸馏和 FourRoom 冷启动使用先前的持久 token 版本。两组结果分别保留。 [AntMaze 技术报告](general_jepa/results/ant_joint_predictive_20261209/REPORT.md) · [活动梯度](general_jepa/results/ant_joint_predictive_20261209/ACTIVITY_GRADIENT.json) · [训练入口复算](general_jepa/results/ant_joint_predictive_20261209/TRAIN_ENTRY_PARITY.json)

## 数据与复算

- [AntMaze 逐菜单](general_jepa/results/ant_joint_predictive_20261209/audit_seed0/REPORT.json) · [逐候选误差张量](general_jepa/results/ant_joint_predictive_20261209/audit_seed0/RAW_METRICS.pt) · [真实后继融合编码](general_jepa/results/ant_joint_predictive_20261209/TRUE_PATHS.pt)
- [PushT 蒸馏数据与日志](general_jepa/results/zero_drift_additive_potential_20261208/stateful_pusht_distillation_20261209/) · [288 条真实续行清单](general_jepa/results/pusht_actual_activity_branches_20261209/manifest.json) · [数值审计目录](general_jepa/results/pusht_actual_activity_branches_20261209/audit/)
- [FourRoom 256 条续行清单](general_jepa/results/stateful_interference_20261209/fourroom/MANIFEST.json) · [实走真值目录](general_jepa/results/stateful_interference_20261209/fourroom/truth/) · [冷启动逐菜单](general_jepa/results/stateful_interference_20261209/fourroom/HELDOUT_COLD.json)
- [复算办法与外部资产](REPRODUCE.md) · [结果复核脚本](verify_results.py) · [文件清单](SOURCE_FILES.json)
