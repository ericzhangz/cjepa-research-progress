# cJEPA · 2026 年 12 月 10 日研究进展

目标是完成整项长程活动。当前机制让目标牵引的预测计算在 LeWM 原生 hidden space 中接续，真实反馈修订已经完成的计算，再由同一状态参与后续候选预测。首轮实走验证接通了第二次决策到第一次真实反馈的学习信用，独立开发根的硬选择仍失败。

## 核心思想和代码

在同样能访问完整历史且总计算量相同的条件下，如果不同目标要求的准备无法同时完成，反馈到达后又来不及补算，提前知道目标可以降低真实决策代价。现行机制保留两枚 192 维 Transformer 内部槽。一次合法动作下，先得到目标条件的事前状态 $p$，再从逐层目标盲的物理读出签发 $P(p)$。真实事实 $y$ 到达时复用该预测图，沿同一原生预测关系求一次局部修订 $C(p,y)=p+L(p)[y-P(p)]$。原样提交 $y$ 为下一段事实锚点。固定 $y$ 时，$D_pC[d]=(I-LG)d+(D_pL[d])e$，两项对应已有计算的延续与证据作用的变化。 [完整推导](research/PRBD_CURRENT_METHOD_20261203.md) · [研究日志](research/PRBD_RESEARCH_LOG_20261210.md)

| 入口 | 用途 |
| --- | --- |
| [Stateful JEPA](general_jepa/stateful_jepa.py#L270) | 原生 hidden 推进、目标隔离的物理读出、缓存预测图、事实修订、私有候选，以及同容量的平方相容对照。 |
| [实走采集](general_jepa/ant_activity_tree_data.py) | 从真实两次决策采集提交、观测与终局。 |
| [活动训练](general_jepa/train_ant_activity_tree.py) | 用真实叶结局计算有限树期望，使活动梯度经过真实前缀、两次事实提交和再次行动。 |
| [机制契约](general_jepa/tests/test_hidden_continuation.py) · [学习契约](general_jepa/tests/test_ant_activity_tree.py) | 核对微分、目标隔离、分支不回写、原生评分和真实再决策的信用。 |

## 实验和证据边界

原生协议配置 H23，raw50／60 的实际计划为 H18／17。评分使用含视觉和本体的完整 384 维目标及计划末两块，每 5 个已完成控制提交一笔观察，每次选择承诺两块。两次选择之后用固定尾部实走到 raw350。第一组 12 叶全部失败；参考覆盖组 12 叶中，拟合来源 50／52 成功 4/4 和 3/4，独立开发来源 64 成功 2/4。

| 两臂各训练两步 | 增量接续 | hidden 空间平方相容 |
| --- | ---: | ---: |
| 来源 52，仅从第二次决策回到 raw55／60 的活动梯度 L2 | 0.001105／0.001140 | 0.013312／0.013382 |
| 独立来源 64，软选择期望失败，训练前 → 后 | 0.678800 → 0.678166 | 0.557087 → 0.550909 |
| 同一来源的硬选择结局 | 失败 → 失败 | 失败 → 失败 |
| 训练、诊断及开发评估耗时 | 315.30 秒 | 118.31 秒 |

两臂各有 49,728 个可训练参数，使用相同菜单和私有前向次数。接收计算成本有差异。当前证据支持活动信用可以跨真实接收传播。事前准备的独立效用及整项任务的原生长程闭环收益仍待验证。 [完整实验报告](general_jepa/results/ant_incremental_20261210/REPORT.md)

## 数据与复核

- [第一组原生菜单结果](general_jepa/results/ant_incremental_20261210/real_tree/VALIDATION.json) · [参考覆盖结果](general_jepa/results/ant_incremental_20261210/reference_tree/VALIDATION.json) · [真实叶标签核验](general_jepa/results/ant_incremental_20261210/reference_tree/RAW_LABEL_AUDIT.json)
- [逐步训练与每次提交梯度](general_jepa/results/ant_incremental_20261210/tree_fit/REPORT.json) · [逐步输出](general_jepa/results/ant_incremental_20261210/tree_fit_stdout.log) · [两组原始数组和检查点入口](general_jepa/results/ant_incremental_20261210/)
- 在本目录运行 `python verify_results.py` 可用标准库复核 JSON 结果。发布包附两份编码树、六个实走数组和两个适配检查点。完整重训练或重采集还需发布版 H-JEPA/LeWM 运行时与权重、AntMaze 环境和源 HDF5。 [文件清单](SOURCE_FILES.json)
