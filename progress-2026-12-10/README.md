# cJEPA · 2026 年 12 月 10 日研究进展

**最新结论**　正常长程活动是中枢调控的首要检验。给定固定活动目标，原生 hidden 推进接续已经形成的计算，真实事实通过精确 Jacobian 约束这次推进。在零创新时，事实修订为零，原生推进与真实锚点提交仍然发生。要验证这份接续有用，需要观察它能否在正常活动中改善后续真实选择与整项活动完成。异常恢复和分布偏移适应是进一步的检验条件。 [正常活动中的计算组织](research/PRBD_CURRENT_METHOD_20261203.md#正常活动中的计算组织) · [当日研究日志](research/PRBD_RESEARCH_LOG_20261210.md)

## 最新代码

| 文件 | 本轮职责 |
| --- | --- |
| [stateful_jepa.py](general_jepa/stateful_jepa.py#L270) | 原生 hidden 推进、目标隔离的物理读出、精确事实修订以及普通原生 hidden 递推对照。 |
| [AntMaze 作者入口与渲染修复](general_jepa/run_author_ant_feasibility.py) · [原生候选采集](general_jepa/ant_standard_activity_data.py) | 原始预算的视觉闭环复跑、真实提交、完整物理探针与真实终局。 |
| [FourRoom 活动采集](general_jepa/fourroom_activity_tree_data.py) | 正常活动下的同根真实分支，以及同一批任务上较晚有效决策点的补采。 |
| [活动信用](general_jepa/train_ant_activity_tree.py) · [正式训练入口](general_jepa/train_standard_ant_activity.py) · [闭环评估入口](general_jepa/evaluate_standard_ant_activity.py) | 正式训练保留完整活动梯度，评分冲突屏蔽只作显式诊断。比较同构纯物理接地、普通原生 hidden 递推和两种目标输入时机。 |

早晚目标臂隔离同构结构内的目标输入时机，完整历史重读和实际响应预算匹配仍待验证。预测信用、真实后继的有限视野评分与菜单覆盖各自归因。有限菜单可以测得菜单内的活动代价差，菜单外最优代价未知。 [学习口径与分解](research/PRBD_CURRENT_METHOD_20261203.md#2026-12-10--标准闭环活动的学习口径)

## 最新实测结果

| 实验 | 真实结果 | 活动学习覆盖 |
| --- | --- | --- |
| AntMaze 本地部署 16×5 | 32 个来源、128 条分支，0 条首达。 | 同根成败差为 0。 [报告](general_jepa/results/ant_standard_activity_20261210/REPORT.md) |
| AntMaze 作者默认 100×90 | 四个事前固定的正常任务首达 **1/4**，任务 1 首达步为 **247**。 | 原顺序运行的任务 1–3 存在全黑渲染。有效结果由任务 0 与三次保留原物理初始状态和目标的孤立进程复跑构成。 [有效面板](general_jepa/results/ant_author_default_20261210/VALID_CAPACITY.json) · [渲染证据](general_jepa/results/ant_author_default_20261210/RENDER_CONTEXT_EVIDENCE.json) |
| AntMaze 作者预算同根拟合 | 4 个来源、16 条分支，4 条首达。 | 成功分支全部来自同一个来源，该来源四条分支均成功。开发组未执行。 [分支记录](general_jepa/results/ant_author_activity_20261210/COLLECTION.json) |
| FourRoom 原生预算 200×90 | 固定时点采集 **24/40** 首达，较晚真实决策点补采 **10/18** 首达。 | 两批同根成败差均为 0。两个面板的决策时点不同，实际第 10 步位置差的中位数分别为 4.88 和 13.99 像素。 [详细报告](general_jepa/results/fourroom_native_activity_20261210/REPORT.md) |

正式学习入口核验完整梯度模式和真实数据覆盖，并在模型加载前结束。**这批新数据的模型优化更新为 0**，正常活动中持续计算能否获得独立收益仍待验证。低预算、作者预算及 FourRoom 的正负终局均保留。 [正式入口结果](general_jepa/results/fourroom_native_recovery_20261210/learning/REPORT.json) · [逐节点选择归因](general_jepa/results/fourroom_native_recovery_20261210/learning/ORACLE.json)

供直接读取的证据包括逐来源和逐候选 JSON、有效 AntMaze 的逐步行为与求解日志，以及三份紧凑编码树。新版数据中的原始 RGB、全部计划银行和序列化模拟器状态仍在采集工作区。复采需已发布的 H-JEPA/LeWM 运行时与权重、任务包和对应仿真环境。 [文件清单](SOURCE_FILES.json)

## 此前的增量接续推导与两次更新

在同样能访问完整历史且总计算量相同的条件下，如果不同目标要求的准备无法同时完成，反馈到达后又来不及补算，提前知道目标可以降低真实决策代价。现行机制保留两枚 192 维 Transformer 内部槽。一次合法动作下，先得到目标条件的事前状态 $p$，再从逐层目标盲的物理读出签发 $P(p)$。真实事实 $y$ 到达时复用该预测图，沿同一原生预测关系求一次局部修订 $C(p,y)=p+L(p)[y-P(p)]$。原样提交 $y$ 为下一段事实锚点。固定 $y$ 时，$D_pC[d]=(I-LG)d+(D_pL[d])e$，两项对应已有计算的延续与证据作用的变化。 [完整推导](research/PRBD_CURRENT_METHOD_20261203.md) · [研究日志](research/PRBD_RESEARCH_LOG_20261210.md)

| 入口 | 用途 |
| --- | --- |
| [Stateful JEPA](general_jepa/stateful_jepa.py#L270) | 原生 hidden 推进、目标隔离的物理读出、缓存预测图、事实修订、私有候选，以及同容量的平方相容对照。 |
| [实走采集](general_jepa/ant_activity_tree_data.py) | 从真实两次决策采集提交、观测与终局。 |
| [活动训练](general_jepa/train_ant_activity_tree.py) | 用真实叶结局计算有限树期望，使活动梯度经过真实前缀、两次事实提交和再次行动。 |
| [机制契约](general_jepa/tests/test_hidden_continuation.py) · [学习契约](general_jepa/tests/test_ant_activity_tree.py) | 核对微分、目标隔离、分支不回写、原生评分和真实再决策的信用。 |

### 此前的两决策混合协议

原生协议配置 H23，raw50／60 的实际计划为 H18／17。评分使用含视觉和本体的完整 384 维目标及计划末两块，每 5 个已完成控制提交一笔观察，每次选择承诺两块。两次选择之后用固定尾部实走到 raw350。第一组 12 叶全部失败；参考覆盖组 12 叶中，拟合来源 50／52 成功 4/4 和 3/4，独立开发来源 64 成功 2/4。

| 两臂各训练两步 | 增量接续 | hidden 空间平方相容 |
| --- | ---: | ---: |
| 来源 52，仅从第二次决策回到 raw55／60 的活动梯度 L2 | 0.001105／0.001140 | 0.013312／0.013382 |
| 独立来源 64，软选择期望失败，训练前 → 后 | 0.678800 → 0.678166 | 0.557087 → 0.550909 |
| 同一来源的硬选择结局 | 失败 → 失败 | 失败 → 失败 |
| 训练、诊断及开发评估耗时 | 315.30 秒 | 118.31 秒 |

两臂各有 49,728 个可训练参数，使用相同菜单和私有前向次数。接收计算成本有差异。当前证据支持活动信用可以跨真实接收传播。事前准备的独立效用及整项任务的原生长程闭环收益仍待验证。 [完整实验报告](general_jepa/results/ant_incremental_20261210/REPORT.md)

### 此前证据与本目录复核

- [第一组原生菜单结果](general_jepa/results/ant_incremental_20261210/real_tree/VALIDATION.json) · [参考覆盖结果](general_jepa/results/ant_incremental_20261210/reference_tree/VALIDATION.json) · [真实叶标签核验](general_jepa/results/ant_incremental_20261210/reference_tree/RAW_LABEL_AUDIT.json)
- [逐步训练与每次提交梯度](general_jepa/results/ant_incremental_20261210/tree_fit/REPORT.json) · [逐步输出](general_jepa/results/ant_incremental_20261210/tree_fit_stdout.log) · [两组原始数组和检查点入口](general_jepa/results/ant_incremental_20261210/)
- 在本目录运行 `python verify_results.py` 可用标准库复核旧两决策实验、当前有效 AntMaze 面板、同根覆盖和新训练的更新数。旧交接仍附两份编码树、六个实走数组和两个适配检查点。 [核验入口](verify_results.py)
