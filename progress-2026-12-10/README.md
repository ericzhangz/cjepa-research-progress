# cJEPA · 2026 年 12 月 10 日研究进展

**2026-12-11 更新**　新增共享原生残差块的双时钟实现、真实前缀重放、Ant 与 FourRoom 的三臂小规模学习、配对真实闭环及可复算训练数据视图。FourRoom 学后 A/B/C 在开发来源25分别 raw160/171/160 首达，来源30均失败。A与事件对照 C 的两源控制逐值相同。固定菜单与一根离策略信用都不能代表全程 on-policy 活动学习。 [本轮完整报告](general_jepa/results/dual_clock_20261210/REPORT.md) · [闭环与逐轨迹](general_jepa/results/dual_clock_20261210/CLOSED_LOOP.md) · [数据视图](general_jepa/results/dual_clock_20261210/DATA_VIEWS.md)

**研究主线**　正常长程活动是中枢调控的首要检验。给定固定活动目标，原生 hidden 推进接续已经形成的计算，真实事实通过精确 Jacobian 约束这次推进。在零创新时，原生推进与真实锚点提交仍然发生。持续计算的活动价值由真实选择和整项活动完成检验。 [正常活动中的计算组织](research/PRBD_CURRENT_METHOD_20261203.md#正常活动中的计算组织) · [完整活动信用](research/PRBD_CURRENT_METHOD_20261203.md#2026-12-10--完整真实活动信用)

## 最新结果 · FourRoom 首轮低成本验证

首轮活动的 24 条真实轨迹共包含 522 次实际选择。均可复现采样，首次到达后没有选择。活动信用来自来源 7 和 11 的 8 条轨迹。最后一笔选择的信用跨 36 次事实提交到达初始角色槽。匹配的活动＋接地与仅接地更新改变了固定菜单上的选择，但在独立来源 25、30 的两组配对中实际控制均逐元素一致，两臂各为 0/2 首达。 [本地核验报告](general_jepa/results/fourroom_first_update_audit_20261210/REPORT.md)

| 阅读入口 | 内容 |
| --- | --- |
| [梯度重建与首轮更新](general_jepa/results/fourroom_first_update_audit_20261210/FIRST_UPDATE_AUDIT.json) · [固定批次比较](general_jepa/results/fourroom_first_update_audit_20261210/FIXED_BATCH.json) | 裁剪前的实际梯度、AdamW 数值复现与同批物理接地对照。 |
| [固定事实干预](general_jepa/results/fourroom_first_update_audit_20261210/INTERVENTIONS.json) · [晚期选择信用](general_jepa/results/fourroom_first_update_audit_20261210/LATE_DECISION_CREDIT.json) | 核对目标准备和单笔修订对后续分差的影响，以及跨真实交互反传。 |
| [四条实际闭环](general_jepa/results/fourroom_first_update_audit_20261210/PAIRED_CLOSED_LOOP.json) · [逐对动作比较](general_jepa/results/fourroom_first_update_audit_20261210/PAIRED_TRACE_CHECK.json) · [逐轨迹入口](general_jepa/results/fourroom_first_update_audit_20261210/EPISODE_SUMMARY.json) | 两个独立来源的实走结局、概率和逐步动作。 |
| [梯度审查代码](general_jepa/audit_fourroom_first_update.py) · [复跑入口](general_jepa/evaluate_fourroom_first_update.py) · [迁移与恢复](general_jepa/results/fourroom_first_update_audit_20261210/MIGRATION.md) | 数据核验、配对更新、固定轨迹和真实闭环。小型检查点见报告。 |

## 此前的 FourRoom 完整活动运行

从原任务初始状态持续决策至真实首达或 raw210。冻结发布版 LeWM 提供原生候选，cJEPA 用持续态预测和选择，所执行的动作每五步接收一次真实观察。训练用同来源留一基线和实际混合策略概率计算整项活动的信用，沿全部真实提交精确反传并保留原生物理接地。每轮 24 条真实活动，聚合更新一次。 [方法与精确微分](research/PRBD_CURRENT_METHOD_20261203.md#2026-12-10--完整真实活动信用) · [冻结协议](general_jepa/results/fourroom_full_activity_20261210/PROTOCOL.json)

| 阅读入口 | 内容 |
| --- | --- |
| [原运行报告](general_jepa/results/fourroom_full_activity_20261210/REPORT.md) · [中断记录](general_jepa/results/fourroom_full_activity_20261210/STOPPED_BY_SCOPE_CHANGE.json) | 前两轮提交更新，首达分别为 2/24、6/24。第三轮只归档 24 条轨迹，未提交更新。 |
| [逐活动摘要](general_jepa/results/fourroom_full_activity_20261210/EPISODE_SUMMARY.json) · [数据索引](general_jepa/results/fourroom_full_activity_20261210/ACTIVITY_MANIFEST.json) | 逐轨迹首达、决定、实际动作、分数、选择概率和真实探针。详情按来源分片。 |
| [训练入口](general_jepa/train_fourroom_full_activity.py) · [真实采集](general_jepa/fourroom_full_activity.py) | 原运行协议与服务器恢复入口。 |
| [精确伴随](general_jepa/full_activity_adjoint.py) · [真实路径核验](general_jepa/results/fourroom_full_activity_20261210/REAL_PATH_ADJOINT.json) · [目标准备干预](general_jepa/full_activity_interventions.py) | 核对真事实梯度、同权重反事实与独立活动评估的证据各自对应。 |

在本目录运行 `python verify_results.py`，可用标准库重新计数实际结局并核对每轮提交记录。完整轨迹张量、求解随机状态和序列化环境快照保存在采集工作区。复采依赖发布模型与任务资产。 [H-JEPA 运行时](https://github.com/kevinghst/H-JEPA) · [发布权重与归一化](https://huggingface.co/jepa-world-models/h-jepa/tree/main/fourroom/fourroom_lewm/seed42) · [官方任务包](https://huggingface.co/datasets/jepa-world-models/h-jepa/tree/main/eval_trajs/fourroom)

## 此前的固定分支代码

| 文件 | 本轮职责 |
| --- | --- |
| [stateful_jepa.py](general_jepa/stateful_jepa.py#L270) | 原生 hidden 推进、目标隔离的物理读出、精确事实修订以及普通原生 hidden 递推对照。 |
| [AntMaze 作者入口与渲染修复](general_jepa/run_author_ant_feasibility.py) · [原生候选采集](general_jepa/ant_standard_activity_data.py) | 原始预算的视觉闭环复跑、真实提交、完整物理探针与真实终局。 |
| [FourRoom 活动采集](general_jepa/fourroom_activity_tree_data.py) | 正常活动下的同根真实分支，以及同一批任务上较晚有效决策点的补采。 |
| [活动信用](general_jepa/train_ant_activity_tree.py) · [正式训练入口](general_jepa/train_standard_ant_activity.py) · [闭环评估入口](general_jepa/evaluate_standard_ant_activity.py) | 正式训练保留完整活动梯度，评分冲突屏蔽只作显式诊断。比较同构纯物理接地、普通原生 hidden 递推和两种目标输入时机。 |

早晚目标臂隔离同构结构内的目标输入时机，完整历史重读和实际响应预算匹配仍待验证。预测信用、真实后继的有限视野评分与菜单覆盖各自归因。有限菜单可以测得菜单内的活动代价差，菜单外最优代价未知。 [学习口径与分解](research/PRBD_CURRENT_METHOD_20261203.md#2026-12-10--标准闭环活动的学习口径)

## 此前的固定分支实测结果

| 实验 | 真实结果 | 活动学习覆盖 |
| --- | --- | --- |
| AntMaze 本地部署 16×5 | 32 个来源、128 条分支，0 条首达。 | 同根成败差为 0。 [报告](general_jepa/results/ant_standard_activity_20261210/REPORT.md) |
| AntMaze 作者默认 100×90 | 四个事前固定的正常任务首达 **1/4**，任务 1 首达步为 **247**。 | 原顺序运行的任务 1–3 存在全黑渲染。有效结果由任务 0 与三次保留原物理初始状态和目标的孤立进程复跑构成。 [有效面板](general_jepa/results/ant_author_default_20261210/VALID_CAPACITY.json) · [渲染证据](general_jepa/results/ant_author_default_20261210/RENDER_CONTEXT_EVIDENCE.json) |
| AntMaze 作者预算同根拟合 | 4 个来源、16 条分支，4 条首达。 | 成功分支全部来自同一个来源，该来源四条分支均成功。开发组未执行。 [分支记录](general_jepa/results/ant_author_activity_20261210/COLLECTION.json) |
| FourRoom 原生预算 200×90 | 固定时点采集 **24/40** 首达，较晚真实决策点补采 **10/18** 首达。 | 两批同根成败差均为 0。两个面板的决策时点不同，实际第 10 步位置差的中位数分别为 4.88 和 13.99 像素。 [详细报告](general_jepa/results/fourroom_native_activity_20261210/REPORT.md) |

固定分支的正式学习入口完成数据覆盖核验，在模型加载前结束。该阶段的模型优化更新为 0。低预算、作者预算及 FourRoom 的正负终局均保留。 [固定分支入口结果](general_jepa/results/fourroom_native_recovery_20261210/learning/REPORT.json) · [逐节点选择归因](general_jepa/results/fourroom_native_recovery_20261210/learning/ORACLE.json)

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
