# 2026-12-12 · cJEPA 原生持续计算与完整活动学习

**主问题**　在有限的原生预测计算中，整项活动的真实完成压力能否让持续发生的内部计算学会改变自身的计算关系，解决普通共享预测计算尚未解决的活动要求？

[先读学习与闭环报告](general_jepa/results/native_activity_response_20261212/learning/REPORT.md) · [计算机制推导](general_jepa/results/native_activity_response_20261212/DERIVATION.md) · [冻结实验协议](general_jepa/results/native_activity_response_20261212/learning/PROTOCOL.md) · [40 条闭环表](EPISODES.csv) · [20 次更新表](UPDATES.csv)

## 这轮实际检验了什么

式（4）让 LeWM 各原生块的两枚工作行参与当前动作条件运算。共享组在真实接续和候选查询中共用该运算，仅查询组保留同样的完整即时计算，等参数普通递推保留原生更新。每组 62,784 个可训练参数。双时钟沿用为计算载体。前瞻、信息选择、判断修订、计算重组织和适应都没有单独的监督信号。

本轮只检验这一具体运算的位置及学习效果。训练用 48 条已归档的完整真实活动、1,025 次决策，20 条活动有非零留一成本差。五组分别做四次更新。正式评估在四个未用于拟合的开发来源上完成 40 条正式实走记录，共 799 次决策。每种部署按来源各运行一次。各组共享同源开局，软硬结果分列。

| 组别 | 软采样成功 | 硬首选成功 | 硬首选首次到达步数，依次为 25、29、30、34 |
|---|---:|---:|---|
| 共享 · 活动与接地 | 0/4 | 3/4 | 171、149、未达、179 |
| 仅查询 · 活动与接地 | 0/4 | 3/4 | 171、149、未达、179 |
| 普通递推 · 活动与接地 | 0/4 | 3/4 | 171、149、未达、179 |
| 共享 · 仅接地 | 0/4 | 4/4 | 172、151、171、177 |
| 仅查询 · 仅接地 | 0/4 | 4/4 | 172、151、171、177 |

**这四个来源上没有观察到共享运算的独立活动收益。** 分别训练的共享与仅查询两组在 1,549 步实走控制上逐值一致。固定共享组权重和开局，仅撤去开局后的真实接续混合，161 次选择中有 0 次改变。该干预按相同真实根重放，没有计入新增实走。共享活动组相对共享纯接地的同根候选物理误差在软、硬两种口径下分别高 6.84% 和 5.70%。

来源 30 首次分叉发生在 raw0。活动组所选控制带的真实短视野几何分数更优，后续闭环却未成功。两组之后各自重规划，不能把终局差单独归到这一次选择。全部来源都是开发面板，未估计完整官方基准成功率。冻结发布版 LeWM 生成候选，本轮没有验证可训练模型直接优化原生动作的部署。

## 沿证据链阅读

| 要核对的问题 | 材料 |
|---|---|
| 为什么比较运算发生的位置 | [前两轮溯源](general_jepa/results/dual_clock_20261210/DECISION_CAUSAL_TRACE.md) · [本轮方法推导](general_jepa/results/native_activity_response_20261212/DERIVATION.md) · [学习前核验范围](general_jepa/results/native_activity_response_20261212/SCOPE.md) |
| 即时查询和真实接续各自做了什么 | [条件混合](general_jepa/stateful_jepa.py#L23) · [原生块调用](general_jepa/stateful_jepa.py#L111) · [真实接续](general_jepa/stateful_jepa.py#L452) · [实际交互](general_jepa/fourroom_full_activity.py) |
| 真实终局怎样进入参数更新 | [训练协议](general_jepa/results/native_activity_response_20261212/learning/PROTOCOL.md) · [完整行为重算](general_jepa/audit_recorded_activity.py) · [活动目标](general_jepa/full_activity_adjoint.py#L93) · [训练实现](general_jepa/train_native_activity.py) · [更新表](UPDATES.csv) |
| 是否改变行动与成功率 | [独立闭环评估](general_jepa/evaluate_native_activity.py) · [实际结果](EPISODES.csv) · [同权重干预](INTERVENTION.csv) |
| 能否排除物理退化和指标混淆 | [报告与首次分叉分析](general_jepa/results/native_activity_response_20261212/learning/REPORT.md) · [原始汇总](general_jepa/results/native_activity_response_20261212/learning/SUMMARY.json) · [统计代码](general_jepa/report_native_activity.py) |
| 怎样核对实现 | [机制与梯度测试](general_jepa/tests/test_native_activity_learning.py) · [拟合干预](general_jepa/results/native_activity_response_20261212/learning/check_fixed_activity.py) · [编码精度](general_jepa/results/native_activity_response_20261212/learning/check_precision.py) |

## 数据口径

- **UPDATES.csv** 每行对应一组的一次参数更新。active 指这一批留一成本差非零的轨迹数。纯接地组也记录离线活动估计，反传的活动梯度为零。
- **EPISODES.csv** 每行对应一次真实部署。first_hit_raw 为 −1 表示达到截止仍未成功。different_steps 按同一来源和选择方式与共享活动组比较，只计共同执行区间。两项物理误差分别按完整签发块和探针块平均。
- **INTERVENTION.csv** 固定共享组权重、开局和私有查询，只撤去开局后真实交互中的混合。按来源与选择方式列出真实根上的首选变化、实选变化和概率总变差。共八行，和正式闭环分开计数。
- **SUMMARY.json** 保留三类比较的分组结果、首次分叉、物理指标与耗时。initial_query 表示同权重干预。

## 复核范围

在本目录用 Python 3.10 及以上运行 `python verify_results.py`，只需标准库即可对照三张表与汇总。核对内容包括成功数、更新数、同根干预、执行分差及按真实块数加权的物理误差。

本目录保留本轮变更与关键源码。沿用的公共依赖见 [12.10 快照](../progress-2026-12-10/)。核验代码时可在本地临时目录复制 12.10 快照，再按相同路径覆盖本目录的 general_jepa 文件。用兼容的 PyTorch 环境运行以下测试，已核对 15 项通过。

~~~shell
python -B -m pytest -q general_jepa/tests/test_native_activity_learning.py general_jepa/tests/test_full_activity_adjoint.py general_jepa/tests/test_fourroom_full_activity.py general_jepa/tests/test_dual_clock_jepa.py
~~~

完整训练和环境重采需要原任务资源、发布版 LeWM、环境初态和本地行为档案。大体积轨迹、逐层过程张量、模型与优化器检查点、重复日志均留在本地。精简数据可直接核对报告中的核心数字，不足以从头重跑训练。
