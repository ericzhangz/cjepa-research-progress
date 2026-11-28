# 本轮已实现的原生响应计算与信息流

2026-11-28。本文记录已发布源码的计算、参数职责与执行范围，不规定后续实验。结果见 [事实报告](runs/prbd_current_frame_read_20261124/NATIVE_RESPONSE_REPORT.md)。

## 同一个响应对象

事实参照是独立零写入编码 `y=φ₀(o)`；实际状态 X 是最新三帧已经提交的完整视觉／本体表征及连接动作。目标和旧准备不会改写事实标签。实际事件 `e=(已执行动作,新事实)` 左接未来测试τ后，source从旧根执行H+1，destination从新根执行H；两个调用的终点相同。

\[
(\mathsf T_e\chi)(\tau)=\chi(e\cdot\tau),\qquad
X^+=G(X,e;\mathcal U_\psi(X,g,e)),\quad
\chi_\theta(X^+;\tau)\approx\chi_\theta(X;e\cdot\tau).
\]

本实现没有独立的p/d头，也不在部署时枚举未来图像求解写入。它以普通实际轨迹中同一终点的目标代价教学两端，接续差单独测量，未加入相互追逐的一致性损失。公开记录来自反馈策略加噪声，已执行动作条件回归不等同于任意未执行动作的干预保证。

## 真实接收与原生消费

`native_response_data.py` 通过原宿主统计处理全部RGB、本体及5个连续二维控制。每张实际图像的冻结最后视觉块之前tokens被缓存；零写入事实与后续写入使用同一缓存。

`amortized_reception.py::prepare` 只消费旧提交窗、目标、公开剩余预算／终止标志及已执行动作。完整旧视觉／本体加动作经P_B进入384维，接入类型、年龄和预算表示，复用冻结末视觉块QKV构成准备K/V。`finish` 用当前完整独立事实生成所有patch的query，读取准备后经过原输出投影，最后由无bias的W_u产生 `[B,6,1,64]` 增益。P_B初始保留视觉384维，W_u零初始化。

`receive` 调用既有 `read_visual`，完整经过输出投影、残差、MLP和归一化，将形成的196×384视觉与当前真实74维本体拼成196×458公共帧，追加并裁回原三帧。持续作用只能经过这些真实接收接续，没有第二份持久记忆。此函数无未来动作候选、未来观察或后果标签参数。

`public_pusht_visual_arrival.py::CommittedDINO` 将提交窗绑定原作者rollout。假想分支仅私有递推，替换动作通道，不向真实状态提交。空条件响应直接用这条原路径；旧数据离开窗口后是否仍有效由删除对照与梯度测量记录。

## 条件χ与同一predictor

`conditional_response.py` 在非空条件调用中加入完整测试动作和实际事实prefix，含类型及相对时刻。条件前缀E仅看E；原窗口H看E及原frame-causal范围。原H的位置索引不因prefix增加而移动。全部条件与空条件共享同一predictor；条件prefix为离线教学和条件响应调用，不能成为真实接收输入或公共状态。

公开均值μ保留全部196×384视觉和原patch-0的74维本体。因实际任务读出是平方距离，响应同时教学归一化平方范数矩q：

\[
q=\operatorname{mean}(\mu^2)+\operatorname{softplus}(s),\qquad
\widehat{E\Phi_g}=q-2\operatorname{mean}(\mu g)+\operatorname{mean}(g^2).
\]

视觉各patch求均值；本体使用原公开patch-0。两组代价相加，本体权重0.5来自此局部试验绑定宿主的训练系数，不标作官方规划alpha。原点预测评分同时报告。二阶矩头读取同一predictor的原始终点输出，先于rollout对中间帧下一动作槽的替换；原返回tokens不改变。该trace修正保留终点训练风险和参数，未重训。

本次 `expected_goal_cost` 用于实际离线响应评分；既有官方planner的点代价接口没有因该函数存在而自动改为M7。没有运行候选规划器。

## 普通经历的教学信息流

1. 先仅用实际前缀形成旧X并接收当前事实，得到新X。
2. 此后才读取实际后续动作、中间事实和终点标签。H1使用空剩余条件；H4同时使用空条件及实际lag2条件。条件均严格早于被评分终点。
3. source prepend已执行动作和当前事实，destination从新根开始；后续动作不重复执行本次到达动作。
4. θ更新完整终点均值／二阶矩校准，接收状态对该更新停止梯度；θ包含原predictor及条件／moment接口，视觉、本体和动作编码器不变。
5. ψ更新实际终点任务代价平方风险；θ参数固定但输入导数保留，梯度穿过此前所有实际接收。ψ只有P_B、W_u、接收类型／年龄／终止表示。

θ为23,529,290参数，ψ为330,240参数。所有模块eval以关闭dropout；参数只在各自更新阶段启用梯度。每个调用以实际标签教学，未来不回填真实接收。64次联合更新共有θ／ψ各64次；每阶段等权平均该次预定source/destination调用，无自由损失倍率搜索。

## 测量职责与删除对照

`response_learning.py` 保留full、zero_all、erase_old_before_current、skip_current、skip_first_write五种同权重对照。erase-old同时改变预测窗旧帧和本次接收，因此 `native_response_consumption_audit.py` 另固定full旧两帧，只替换以擦除准备产生的当前帧，隔离本次接收路径。所有比较复用相同实际事实、目标、动作后缀和终点标签；不构造第二份物理未来。

报告同时测量χ两端真值风险、两端平方差、原生完整终点MSE、moment校准和逐回合有符号收益。根raw30的首次写入raw15已出窗；原三帧为raw20/25/30。这些是局部计算测量，未提供整回合成功率、物理同线索孪生后果或活动解除结果。

## 文件依赖与发布边界

核心入口及数据与测试位于 [runs/prbd_current_frame_read_20261124](runs/prbd_current_frame_read_20261124/)。原生视觉接收还引用 [prbd_dino_arrival_native_probe.py](research/p1a/prbd_dino_arrival_native_probe.py) 和 [native_write.py](runs/prbd_janus_finite_write_20261123/native_write.py)。复用的 `public_visual_gain_learning.read_split` 在导入时还引用 [implicit.py](runs/prbd_janus_joint_step_20261123/implicit.py)，故本版保留该依赖；本轮接收学习不调用旧隐式求解器。

原16步PCA实现存为 `response_learning_archived_pca.py`，相关旧审计显式引用它。本次没有替换历史JSON结果。原生GPU复演依赖外部模型、DINO、NPZ和本轮检查点；公开JSON摘要和CPU接口测试不需要这些二进制资产。外部作者相关源码及原许可继续保留，未将局部代码集合声明为完整外部仓库。
