# cJEPA · 2026 年 12 月 9 日研究进展

**首轮 AntMaze 活动训练已走完 12 个拟合来源的 383 个菜单。** 同一个联合预测系统接续真实交互，让事前目标通过内部状态影响后续证据写入，并从真实候选结局学习。开发集证实了准备目标对后续写入的影响，完整持续态尚未表现出任务收益。 [首轮完整报告](general_jepa/results/ant_joint_predictive_20261209/fit_full_pass/REPORT.md)

## 核心思想与代码

每个物理转移从本次物理预测初始化新的终点槽 \(v\)，仅 \(u\) 跨转移接续。真实观察钳位 \(v\)，自由预测和同化沿同一平方相容能量推进。\(P(u;z,a)\) 在固定 \(u,z,a\) 下与目标无关，目标通过内部提议 \(M(u;z,a,g)\) 组织演化。\(D^\star\) 使用相同步数、无新证据反事实下的第二次 Jacobian，隔离第一笔证据额外改变第二次读取的那一项。 [公式与训练信用](research/PRBD_CURRENT_METHOD_20261203.md) · [联合动力学](general_jepa/stateful_jepa.py#L129) · [实走候选损失](general_jepa/activity_completion.py)

## 首轮正式训练与开发集

用真实候选的活动结局监督原生视觉评分。同时将每次真实钳位前的实际预测和有实到后继的候选预测做接地。槽位非相容只记录，C/B/\(D^\star\) 用于训后机制归因。固定拟合探针的活动代价从 0.7024 升至 0.7238，成功首选保持 6/12。383 步均触发全局裁剪，裁剪前范数峰值为 \(1.44\times10^{14}\)。单路径上测得负曲率与 Euler 二次项共同引起放大，峰值成因仍未归因。 [训练源码](general_jepa/train_stateful_jepa.py) · [冻结协议](general_jepa/results/ant_joint_predictive_20261209/fit_full_pass/PROTOCOL.json) · [曲率诊断](general_jepa/results/ant_joint_predictive_20261209/fit_full_pass/CURVATURE.json)

| 固定开发集对照 | 成功首选 | 原目标成功首选 | 完整态配对胜／负 |
| --- | ---: | ---: | ---: |
| 完整同化 C | 17/56 | 6/21 | — |
| 单次证据写入 B | 20/56 | 9/21 | 1／4 |
| 无新证据 Jacobian 对照 \(D^\star\) | 17/56 | 6/21 | 2／2 |
| 保持真实锚点的根态重置 | 17/56 | 6/21 | 4／4 |
| 仅置换真实前缀的准备目标 | 22/56 | 9/21 | 2／7 |
| 发布版 LeWM | 18/56 | 8/21 | 7／8 |

准备目标置换只发生在 raw0 至 raw45，随后的真实反馈、推演和候选评分使用原目标。同一创新的首步写入差 RMS 中位数为 0.00245，19 个菜单发生改选。完整态相对该反事实净负 5 个菜单。要归因于活动学习本身，仍需同构训练对照。活动完成率仍需在真实长程闭环上验证。 [回放源码](general_jepa/audit_joint_ant.py) · [分组与逐菜单 JSON](general_jepa/results/ant_joint_predictive_20261209/fit_full_pass/DEV_AUDIT/REPORT.json)

## 此前的冷启动与数据准备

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

- [本轮逐步训练 JSONL](general_jepa/results/ant_joint_predictive_20261209/fit_full_pass/TRAIN.jsonl) · [同菜单拟合探针](general_jepa/results/ant_joint_predictive_20261209/fit_full_pass/FIT.json) · [训后误差张量](general_jepa/results/ant_joint_predictive_20261209/fit_full_pass/DEV_AUDIT/RAW_METRICS.pt) · [第 383 步适配权重](general_jepa/results/ant_joint_predictive_20261209/fit_full_pass/model.pt)
- [AntMaze 逐菜单](general_jepa/results/ant_joint_predictive_20261209/audit_seed0/REPORT.json) · [逐候选误差张量](general_jepa/results/ant_joint_predictive_20261209/audit_seed0/RAW_METRICS.pt) · [真实后继融合编码](general_jepa/results/ant_joint_predictive_20261209/TRUE_PATHS.pt)
- [PushT 蒸馏数据与日志](general_jepa/results/zero_drift_additive_potential_20261208/stateful_pusht_distillation_20261209/) · [288 条真实续行清单](general_jepa/results/pusht_actual_activity_branches_20261209/manifest.json) · [数值审计目录](general_jepa/results/pusht_actual_activity_branches_20261209/audit/)
- [FourRoom 256 条续行清单](general_jepa/results/stateful_interference_20261209/fourroom/MANIFEST.json) · [实走真值目录](general_jepa/results/stateful_interference_20261209/fourroom/truth/) · [冷启动逐菜单](general_jepa/results/stateful_interference_20261209/fourroom/HELDOUT_COLD.json)
- [复算办法与外部资产](REPRODUCE.md) · [结果复核脚本](verify_results.py) · [文件清单](SOURCE_FILES.json)
