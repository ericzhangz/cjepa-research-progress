# 已执行实现与信息流

> 本文件保留11月27日首次发布的16步PCA子路径。11月28日完整原生响应实现及数据见 [本轮报告](runs/prbd_current_frame_read_20261124/NATIVE_RESPONSE_REPORT.md)。

本文件描述本目录源码执行的运算。有限 Q4 参考与 DINO 学习脚本是两项不同的实现；后者只使用空后继事件 `v=∅`。

## 1. 宿主与张量

宿主由 `public_pusht_host.load_public_host` 加载 PhysiCalWorld 发布的 PushT Vanilla 检查点，序列化 epoch 为10。世界模型、视觉编码器、动作编码器和本体编码器均为冻结、eval 状态。

| 张量/配置 | 数值 |
|---|---|
| DINO 编码输出 | 196个patch × 384维 |
| 本体编码 | 74维，复制到每个patch |
| 动作编码 | 10维；五个环境动作各含两个分量 |
| predictor token 总宽度 | 468 = 384 + 74 + 10 |
| predictor | 6块，最多3帧上下文 |
| 视觉末块写入控制量 u | `[1,6,1,64]`，384维 |
| 原始公开本体输入 | pusher位置和两维零填速度，随后按作者统计归一化 |
| H1 / H4 | 5 / 20 个环境步 |

原始图像为224×224，经宿主变换后送入196×196的 DINO。`NativeArrival.prepare_visual` 缓存当前真实图像在 DINO 最后一块之前的 token；该缓存不读取工作响应或未来数据。

## 2. χ 的实际定义

`NativeResponses` 在8个拟合回合的 raw10–50 真实帧上，收集固定目标区域的视觉均值，计算 PCA，固定前两个轴、中心和尺度。两个轴解释这些拟合样本总方差的0.4951290739。固定区域来自公开 T 形几何，包含 patch `[89,90,104,105,117,119]`。

对原生窗口 X，内部测试动作 q 固定为五条指向绝对坐标 `(256,256)` 的控制。它在接收阶段不读取本回合未来实际命令。χ 定义为：

\[
\chi(X)=\tanh\!\left(\frac{(\operatorname{Mean}_{g}\,P_{\rm native}(X,q)-\mu)V_2}{\sigma_2}\right).
\]

其中 `P_native` 是同一个冻结 predictor，`Mean_g` 只池化固定六个patch的视觉分量。没有另一个预测 χ 答案的输出头；PCA 统计由真实图像编码拟合，之后不接受训练更新。本实现没有将 χ 监督为非空未来事件条件下的期望值。

## 3. 一次真实到达的接续

接收前的 s 是上一次实际提交窗口的 χ。动作 a 是本次已经执行的五步归一化命令，再取 tanh。本次事实 y 有4维：当前图像的独立原生编码经过上述固定两维读出，以及两维公开位置的归一化值再取 tanh。y 不从写后表征生成。

代码采用：

\[
r=[s,a,y]\in(-1,1)^{16},\quad
\psi=[1,r,s\otimes y]\in\mathbb R^{25},
\]
\[
p_j=w_j^\top\psi,\quad
d_j=1+c_j^\top r,\quad
c_j=\frac{v_j}{1+\|v_j\|_1},\quad
T_j=p_j/d_j.
\]

分子50个、分母32个可训练标量，共82个。分母不表示事件概率。有限参数下 `||c_j||₁<1`，因此 `d_j>0`。代码不裁剪 T，也不以 epsilon 替代分母。目标仅在接收开始时计算一次。

`NativeResponses.arrival` 通过已有的 `NativeArrival.read_visual` 修改当前图像在视觉末块的 key-affinity。对 patch 查询及 patch 来源，原 logits 上增加

\[
\frac{q_i^\top(u\odot W_Kh_j)}{\sqrt{64}}.
\]

原 patch 来源组的总注意力质量保持，组内重新 softmax。随后执行原 value 聚合、输出投影、残差、MLP 和最终归一化。写后视觉表征与本次真实本体编码拼接，进入同一个 predictor 的滚动窗。

## 4. R2 局部求解与实际提交

令 `R(u)=χ(G(X,a,o;u))`。实验在 `u=0` 计算 J，使用一次局部解：

\[
u=J^\dagger\,[T-R(0)].
\]

求解器源码支持1至3次线性化；本次协议固定为1次。满行秩使用 `Jᵀ(JJᵀ)⁻¹`，秩亏使用 J 的伪逆。原生前向为 float32，小矩阵求解为 float64；秩判定使用矩阵维数乘原生精度 epsilon 的相对阈值。源码同时记录线性投影残差和实际非线性响应残差。

提交后，下一笔接收读取的是实际 `χ(G(u))`，不是目标 T。原生窗口移除最早一帧并加入本次写后真实帧。想象预测只在私有滚动窗内展开，没有提交真实状态。

训练中的 `create_graph=True` 对这一有限步程序求导，包含 J 和线性解，不把 J 作为常数。数值秩分支本身按本次已选分支处理。该代码没有计算非线性约束的全局最小范数解。

## 5. 普通单轨监督与时间索引

| 项目 | 已执行设置 |
|---|---|
| 起始真实窗口 | raw0、5、10 |
| 连续真实到达 | raw15、20、25、30 |
| 每次接收动作 | 紧邻该到达之前的5条已执行动作 |
| 最终真实读根 | raw30 |
| 未来监督 | raw35、40、45、50及对应实际执行命令 |
| 损失 | 固定6个patch的384维视觉编码 H1–H4 MSE |

初始化仅用拟合集32个相邻真实窗口，回归裸宿主的下一响应；分母初始化为1，分子取线性最小范数解。没有把未来优化所得的逐例最优写入当成状态标签。

随后固定16次 Adam 更新、学习率0.001、seed0。每次更新累积全部8个拟合回合，回合内四次接收不断开梯度。后续真实编码只作为损失目标，后续已记录动作只用于从 raw30 展开实际后果。所有宿主参数保持冻结。训练记录包含 step0 至 step16；step16记录最终模型，不再执行一次更新。

## 6. 发布代码的调用关系

```text
response_learning_archived_pca.py
  ├─ public_visual_gain_learning.read_split       原公开输入与归一化
  ├─ predictive_relation_learning.goal_mask       固定六patch掩码
  ├─ NativeResponses.chi / RationalLaw            原生响应与p/d
  ├─ response_write.write                        本轮R2求解
  └─ PublicVisualArrival → NativeArrival.read_visual
       └─ 原DINO末块 → 原predictor → 实际H1–H4损失

response_audit.py                                 同一输入下只替换旧s
response_native_gradient_check.py                 原生有限步梯度核验
planning_pair_metrics.py                          已给定候选成功标签的计分
```

发布中的旧 `native_write.py`、`implicit.py` 和 `predictive_relation_receiver.py` 是既有模块的导入依赖。当前 `response_learning.replay` 调用 `response_write.write`；未调用旧 GN 接收或旧 ridge 形成器。它们的历史主入口没有在本轮执行。

本次 scorer 可计算“存在成功也存在失败候选的根中错过成功候选的比例”，接受多个成功候选，并单列已在前缀成功的回合。代码单元检查使用数值数组；本包没有对应的物理候选池、官方成功标签或整回合规划结果。
