# LeWM 原生接收与任务评分

## 从实际动作到原生预测

1. 每个真实接收块含五条已执行的 8 维控制。接收器以活动态、客观短窗、这一控制块的动作编码、公开目标和原活动剩余时间计算各视觉头的 gain。当前图像和具体规划查询此时均未进入 Prepare。[活动态与 Prepare](runs/prbd_lewm_tension_20261130/tension.py) · [实际部署入口](runs/prbd_lewm_tension_20261130/ant_activity/planning_consumer.py)
2. 当前 RGB 和本体输入到达后，Ant 的原生视觉接收调整末视觉块 CLS 查询对 patch keys 的 logits。它在原 257 个来源上计算 softmax 差，经宿主的 value、输出投影、残差、MLP、归一化与视觉/本体融合生成 384 维提交表征。独立普通编码进入下一个客观短窗。[视觉接收源码](runs/prbd_lewm_tension_20261130/ant_activity/ant_host.py)
3. Advance 将本次真实提交和同一合法上下文写入活动态。下一次实到用该状态形成新的 gain。规划以当前已提交表征为根，候选预测使用实际动作条件 predictor。查询期间的想象轨迹不提交到公共状态。[活动态接续](runs/prbd_lewm_tension_20261130/tension.py) · [预测及规划消费](runs/prbd_lewm_tension_20261130/ant_activity/planning_consumer.py)

Ant 的适配入口位于原预测器首个条件块之后。原生 last2 代价和学习所得的累计任务评分有独立入口。当前首达入口区分 reset 后已发生的证据、后续逐块首次命中和截至原活动截止尚未命中。部署权重固定。[Ant 适配](runs/prbd_lewm_tension_20261130/ant_activity/ant_host.py) · [首达评分](runs/prbd_lewm_tension_20261130/ant_activity/first_arrival.py)

## 训练与实际对照

- Visual AntMaze 的旧 32 目标试验先接收真实前缀，随后用实走的 23 个块展开预测。任务标签是同一活动在原 350 个控制内是否曾命中。逐步位置只用于构造标签。一条物理行为轨迹可配多个声明目标，视觉和控制输入在目标之间共享。[训练及加载入口](runs/prbd_lewm_tension_20261130/ant_activity/learn_factual.py) · [训练协议](runs/prbd_lewm_tension_20261130/ant_activity/extension_protocol.json)
- `no_prep` 使用同一个适配预测器和评分器。精确晚读在查询时完整重放相同事实和接收程序。匹配晚读还提供同样的活动态查询读出，只屏蔽旧态进入指定视觉增益的路径。完整程序与匹配晚读的关联测量由共有入口生成。[匹配接收与评分](runs/prbd_lewm_tension_20261130/ant_activity/learn_matched_reception.py) · [归因报告代码](runs/prbd_lewm_tension_20261130/ant_activity/report_matched_reception.py)
- 成对接收接口用相同批大小和原生视觉末层分别读取首帧，普通接收的 gain 为零。处理第二帧时只替换由这次首帧差异形成的 gain，直接历史及动作不变。冻结回放记录了两路的第二笔增益、提交、预测和评分。[成对接收实现](runs/prbd_lewm_tension_20261130/ant_activity/learn_factual.py) · [冻结回放入口](runs/prbd_lewm_tension_20261130/ant_activity/paired_receipt_replay.py)
- 早读与晚读分别从同一初始化更新接收器与活动态查询投影。原生宿主、已适配入口和首达头固定。晚读屏蔽旧活动态参与当前视觉增益的依赖。两臂查询时均能读取本笔提交后的活动态，共用已执行动作块与真实结算。[训练协议](runs/prbd_lewm_tension_20261130/ant_activity/original_goal_data/matched_reception_learning/protocol.json) · [持出评分入口](runs/prbd_lewm_tension_20261130/ant_activity/report_matched_reception.py)

## 有限响应参照

在一个有限条件响应表里，真实事件到达使旧响应函数在该事件上部分求值，仍保留后来可能出现的证据与请求。若公开观察只区分一个包含多个精细事件的集合，该集合的后果条件均值按各精细事件在当前历史下的真实概率加权。两段历史的逐事件均值可以相同，而合并事件均值不同。发布的解析例给出 −2/3 和 −1/9，等权历史被合并后增加的均方风险是 1/18。该结果适用的观察域由实际可用的读取事件及接续定义。[有限参照代码](runs/prbd_lewm_tension_20261130/conditional_preparation_reference.py) · [发布复算](recompute_summary.py)
