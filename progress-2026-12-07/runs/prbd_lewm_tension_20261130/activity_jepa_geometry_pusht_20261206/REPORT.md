# 单状态低秩几何：PushT 开发试验


## 摘要与实验口径

本文件汇总同一单状态几何原型的既有实验、逐笔张量与闭环记录，以及闭环完成后为解释训练前结果追加的固定候选复算。初始模型的“7/8”是八个相关开发回合中，50 个环境步内曾达到环境成功条件的数量；不是逐样本分类准确率，也不是从未训练过的完整世界模型。它使用已有 PushT 预训练 LeWM。原生、初始及训练后均使用同一 8 组开发任务与预算；数字不用于泛化或显著性声明。第 4 节的 2×2 与下文两项评分分解均为固定候选离线分析，不能替代完整闭环消融。

部署时间顺序为：实际初始 RGB 经 LeWM 编码形成短窗；真实已执行动作输入同一原生预测器生成先验；下一笔真实 RGB 形成事实编码并经低秩规则提交短窗；规划时从该公共短窗复制分支，动作条件展开后用同一场计算路径代价，选择候选；仅实际执行动作与真实观察进入公共状态。模型在初始目标图上即可计算势能，不必等待第一笔真实同化。最大短窗是原生宿主的三帧，不能把这次原型称为完全无历史状态的单张量系统。

## 本轮实现与上轮代码的对应

- 继承冻结的 LeWM encoder、projector、动作编码器、预测器和环境接口；保留 128 候选、15 轮 CEM、13 精英、seed 0、每 5 环境步接收和官方环境成功判据。
- 将上轮四个工作槽和其目标残差调制读出替换为当前低秩同化；沿用宿主短窗。新几何场和新路径评分不是从上轮工作槽参数初始化，不能把上一轮收益当作本轮已继承。当前 `LayerNorm(384)+Linear(384,1536)` 包含 **592,128** 个可训练参数，上轮 ActivityJEPA 为 **148,224**，约四分之一；两者规划预算相同，但参数规模和评分计算不同，不能称为等参数或等算力对比。
- 结果同时改变了接收与评分：第一次动作前接收尚未发生，但两个新旧方法的评分已经不同。固定根 2×2 用于区分离线预测，不等于训练或闭环中的完全因果消融。
- 两份 proposal、已有 ActivityJEPA 主模型和旧实验结果未在本轮改写；本报告及原始复算数据独立保存。

## 算法、范围与预先固定选择
本试验实现用户方案的同一低秩场用于真实证据同化与候选路径评分；8 个目标、起点和环境沿用上轮开发面板，未搜索参数。它是候选实现的有限试验，不是完整用户方案的复现。

单个连续状态通过最多三帧原生 LatentContext 进入冻结 LeWM。r=8；L(p,g)=Linear(LayerNorm([p,g]))/sqrt(192)，PyTorch 默认权重初始化、随机种子 0；g 为公开目标。真实帧到来时计算 e=s−p 和 z=p+L(I+LᵀL)⁻¹Lᵀe，再提交真实动作和 z。候选只读公共上下文，冻结预测器先以无直接 g 的动作条件运算展开，再以同一 L 逐步计算 V=0.5||Lᵀ(z−g)||²+0.5||z−g||²；CEM 成本为 V_H+0.2∑_{h=1}^{H−1}V_h。预测器参数不接目标，但其上下文已经受目标条件同化影响。

该 PSD 场本身不满足严格正定黎曼度量；其获得的更新在增益特征方向上收缩，并不保证位于编码流形。低秩空间外恰好保留先验。gamma=0.5 是势能中的基础项而非同化矩阵基项；0.2 为固定五模型步下的路径权重，不声称最优。

训练仅采用已真实执行、同根候选间的成败排序：24 个根中 episode 0–3 的各 h 为拟合组，4–7 为检查组；排除同一前缀已经首达的根，以及缺少成功/失败混合标签的根。最终训练用 9 个混合根，256 次 Adam 1e−4，无新仿真标签或调参。loss=mean softplus(J_success−J_failure)，数据取上轮真实执行的 16 个固定候选；候选标签是在25步后续内曾成功。未实现建议中的目标邻域曲率增强、长期可预测性约束、低秩正交正则，因而不能说复现了全部训练方案。活动监督只见到既有短窗口、开发前缀与分支的结果，并不是新独立长程数据。

48 回合闭环采用作者相同本地环境、128 候选、13 精英、15 轮 CEM，每5步真实接收，50步预算，h=5/15/25；初始与拟合后各24回合。模型参数冻结，仅部署状态随事实更新。旧原生 LeWM 和 ActivityJEPA 为相同开发任务、预算的此前记录。

## 数学与梯度检查
2项数学契约通过：Woodbury同化与完整线性系统解一致、零创新精确零修订；K特征值数值位于[0,1)，V(g,g)=0。系统环境 pytest 2项通过；camera训练环境直接调用两项测试函数通过（该环境未安装pytest）。同一个真实前缀排名损失对接收L输出和评分L输出的梯度范数分别为 0.001150726、0.005277449；这证实梯度通路存在，不代表任务功能成立。

## 固定前缀模型学习前后
|分组|状态|混合根数|成功-失败候选对排序正确|错过有可行候选的根|首笔创新RMS均值|首笔修订RMS均值|
|---|---|---:|---:|---:|---:|---:|
|fit|before|9|257/336|5|0.078063|0.003576|
|fit|after|9|317/336|0|0.078063|0.035891|
|check|before|8|395/483|0|0.091484|0.004722|
|check|after|8|395/483|0|0.091484|0.021958|
候选对来自同一根并不相互独立；检查组的后续真实分支在早前实验中已用过。

## 同根、同候选的2×2检查
保持真实前缀、目标、16候选及其真实后果固定，分别替换原生事实提交/几何事实提交和原生终点平方距离/几何整条轨迹势能；排除前缀已首达。此为离线排序检查，不是完整CEM闭环归因。
|分组|事实短窗|候选评分|混合根错过数|成功-失败候选对排序正确|
|---|---|---|---:|---:|
|fit|native|native|5/9|256/336|
|fit|native|geometry|3/9|280/336|
|fit|geometry|native|5/9|273/336|
|fit|geometry|geometry|0/9|317/336|
|check|native|native|0/8|393/483|
|check|native|geometry|0/8|405/483|
|check|geometry|native|0/8|386/483|
|check|geometry|geometry|0/8|395/483|

## 50步闭环
首达为50步内曾成功，末态为第50步成功；括号为4个episode检查根中的首达。所有8根均为历史开发根，拟合根的闭环属于训练内任务，检查根也不是独立正式基准。
|h|方法|首达/8|末态/8|检查组首达/4|
|---:|---|---:|---:|---:|
|5|native_lewm（上轮）|7|0|3|
|5|trained_activity（上轮）|4|0|1|
|5|几何initial|7|2|3|
|5|几何trained|4|3|2|
|15|native_lewm（上轮）|4|0|2|
|15|trained_activity（上轮）|5|2|2|
|15|几何initial|7|4|3|
|15|几何trained|4|2|2|
|25|native_lewm（上轮）|6|6|4|
|25|trained_activity（上轮）|7|7|4|
|25|几何initial|7|7|3|
|25|几何trained|4|2|2|

初始/训练后在首达后每一步持续成功直到 raw50 的数量分别为：h=5 的 0/8、0/8；h=15 的 0/8、1/8；h=25 的 1/8、1/8。若第一次成功正好在 raw50，该定义仅有一个成功时刻，不代表更长期稳定。

每个 h、每个 episode 的初始与训练后动作都在 raw1 即分歧：首次规划时状态还没有经过新观察同化，但两者使用了不同的 L 和路径势能。因此这些闭环差异不能单独归因于真实接收。

|h|episode|初始首达 / 末态|训练后首达 / 末态|首次动作分歧|
|---:|---:|---|---|---:|
|5|0|15 / 否|13 / 否|1|
|5|1|13 / 否|— / 否|1|
|5|2|13 / 否|— / 否|1|
|5|3|11 / 否|9 / 是|1|
|5|4|6 / 是|6 / 是|1|
|5|5|5 / 是|5 / 是|1|
|5|6|— / 否|— / 否|1|
|5|7|10 / 否|— / 否|1|
|15|0|35 / 否|16 / 是|1|
|15|1|18 / 否|— / 否|1|
|15|2|15 / 否|— / 否|1|
|15|3|11 / 是|10 / 否|1|
|15|4|6 / 是|6 / 否|1|
|15|5|5 / 是|5 / 是|1|
|15|6|— / 否|— / 否|1|
|15|7|12 / 是|— / 否|1|
|25|0|22 / 是|17 / 否|1|
|25|1|18 / 是|— / 否|1|
|25|2|15 / 是|— / 否|1|
|25|3|11 / 是|10 / 否|1|
|25|4|6 / 是|6 / 是|1|
|25|5|5 / 是|5 / 是|1|
|25|6|— / 否|— / 否|1|
|25|7|12 / 是|— / 否|1|

## 闭环每笔事实吸收
每格为八回合在该步均值：创新 RMS、修订 RMS、修订RMS/创新RMS、创新平方范数落入L列空间的比例。初始与训练后轨迹从第一步即分叉，这些是各自轨迹的观测量，非固定事实因果对照。rank空间投影占比不等同于最终修订占比。逐回合增益特征值见各 BLOCKS.jsonl。
|h|raw步|初始：创新 / 修订 / 幅度比 / 投影占比|训练后：创新 / 修订 / 幅度比 / 投影占比|
|---:|---:|---|---|
|5|5|0.2347 / 0.0113 / 0.0562 / 0.0471|0.3288 / 0.0591 / 0.2464 / 0.2065|
|5|10|0.3744 / 0.0167 / 0.0493 / 0.0399|0.4912 / 0.0607 / 0.1536 / 0.1101|
|5|15|0.3835 / 0.0172 / 0.0495 / 0.0379|0.5198 / 0.0555 / 0.1414 / 0.0988|
|5|20|0.3941 / 0.0158 / 0.0467 / 0.0352|0.5649 / 0.0693 / 0.1542 / 0.1061|
|5|25|0.3838 / 0.0155 / 0.0469 / 0.0348|0.5825 / 0.0772 / 0.1510 / 0.0987|
|5|30|0.4044 / 0.0163 / 0.0472 / 0.0352|0.5930 / 0.0674 / 0.1425 / 0.0830|
|5|35|0.4081 / 0.0165 / 0.0467 / 0.0345|0.6279 / 0.0666 / 0.1140 / 0.0625|
|5|40|0.4068 / 0.0164 / 0.0453 / 0.0324|0.6430 / 0.0710 / 0.1137 / 0.0617|
|5|45|0.4323 / 0.0173 / 0.0447 / 0.0331|0.6589 / 0.0656 / 0.1096 / 0.0617|
|5|50|0.4478 / 0.0179 / 0.0424 / 0.0298|0.6628 / 0.0674 / 0.1134 / 0.0627|
|15|5|0.2347 / 0.0113 / 0.0562 / 0.0471|0.3288 / 0.0591 / 0.2464 / 0.2065|
|15|10|0.2940 / 0.0130 / 0.0507 / 0.0404|0.4572 / 0.0484 / 0.1388 / 0.0918|
|15|15|0.2916 / 0.0137 / 0.0528 / 0.0402|0.4770 / 0.0505 / 0.1733 / 0.1280|
|15|20|0.3162 / 0.0149 / 0.0521 / 0.0417|0.4894 / 0.0417 / 0.1228 / 0.0844|
|15|25|0.3145 / 0.0147 / 0.0516 / 0.0395|0.5510 / 0.0573 / 0.1262 / 0.0798|
|15|30|0.3293 / 0.0151 / 0.0509 / 0.0387|0.5540 / 0.0537 / 0.1163 / 0.0644|
|15|35|0.3371 / 0.0142 / 0.0474 / 0.0351|0.5868 / 0.0561 / 0.1120 / 0.0673|
|15|40|0.3492 / 0.0148 / 0.0494 / 0.0366|0.6280 / 0.0628 / 0.1197 / 0.0770|
|15|45|0.3455 / 0.0147 / 0.0495 / 0.0372|0.6529 / 0.0623 / 0.1074 / 0.0649|
|15|50|0.3597 / 0.0154 / 0.0487 / 0.0360|0.6647 / 0.0562 / 0.0942 / 0.0556|
|25|5|0.2347 / 0.0113 / 0.0562 / 0.0471|0.3288 / 0.0591 / 0.2464 / 0.2065|
|25|10|0.2940 / 0.0130 / 0.0507 / 0.0404|0.4572 / 0.0484 / 0.1388 / 0.0918|
|25|15|0.2916 / 0.0137 / 0.0528 / 0.0402|0.4770 / 0.0505 / 0.1733 / 0.1280|
|25|20|0.3131 / 0.0140 / 0.0497 / 0.0381|0.4832 / 0.0429 / 0.1371 / 0.0887|
|25|25|0.3100 / 0.0139 / 0.0502 / 0.0376|0.5098 / 0.0425 / 0.1097 / 0.0603|
|25|30|0.3239 / 0.0143 / 0.0495 / 0.0372|0.5084 / 0.0372 / 0.1037 / 0.0648|
|25|35|0.3311 / 0.0146 / 0.0495 / 0.0376|0.5200 / 0.0383 / 0.0891 / 0.0535|
|25|40|0.3347 / 0.0143 / 0.0477 / 0.0354|0.5309 / 0.0446 / 0.1012 / 0.0624|
|25|45|0.3395 / 0.0140 / 0.0458 / 0.0338|0.5421 / 0.0421 / 0.0959 / 0.0593|
|25|50|0.3461 / 0.0143 / 0.0468 / 0.0345|0.5601 / 0.0422 / 0.0964 / 0.0550|

## 训练前高首达的补充核查：候选、评分与时间边界

本节在闭环完成后从保存的状态、图像、候选、代价和动作追加复算，没有重新训练。初始几何权重 `INITIAL.pt` 在几何训练 optimizer 创建与 256 次更新之前保存，评估按文件分别加载初始和训练后参数。初始与训练后线性层权重的 L2 差约 3.1672；评估未见将训练后场误载为训练前场。目标图从任务预设目标 RGB 提供，`state[25]` 参与环境目标与事后成功核查；检查的路径没有将候选未来真值输入模型。**数据用于过往开发及 LeWM 预训练相关数据不等于已发现部署期目标泄漏；它限制独立泛化。**

### 初始真实状态与第一个已选动作

在三个 h × 8 个任务共 24 组比较里，初始几何和原生 LeWM 的初始 RGB、已记录的初始七维状态以及首次规划第一轮 128 个 CEM 候选逐元素相同；首次执行动作在 raw1 已有差异。首轮候选成本排序 Spearman 范围约 0.9640–0.9835，前 13 个候选集合的交集为 10–13。这个排序比较只覆盖第一轮固定候选；两个评分方式驱动后续 CEM 精英更新与最终动作，所以最终动作仍可能不同。由于还未接收新的真实观察，这一最早动作差异发生在几何同化之前，关联首次规划路径评分，而非该次真实接收。

| 重规划间隔 h | 初始几何首达 | 其中发生在首段已计划动作执行期间 | 第一段动作结束 |
|---:|---:|---:|---:|
| 5 | 7/8 | 1/7 | raw5 |
| 15 | 7/8 | 5/7 | raw15 |
| 25 | 7/8 | 7/7 | raw25 |

特别是 h=25 的 7 次首达分别在 raw5、6、11、12、15、18、22，均早于第二次规划。执行期间仍每 5 步接收真实观察，只是当段动作已经决定，接收结果不能改变当段已经选择的动作。这些首达不能据此归因给接收器改善；它们也不证明新评分是全部原因。逐根、raw1 动作与首次规划比较见 首次规划和轨迹复算（原工作区资料） · 复算脚本（原工作区资料）。

#### 初始几何与原生 LeWM：逐回合首次动作和首达

动作是首个已执行的二维相对控制，保留三位小数；“—”表示 50 步内未首达。两方法相同种子初始候选的前 13 集合交集只反映首轮。所有首个动作的最大绝对差均超过 `1e-6`。

| h | episode | 原生首动作 | 初始几何首动作 | 原生首达 raw | 几何首达 raw | 首轮前13交集 | 几何首达在首段内 |
|---:|---:|---|---|---:|---:|---:|---|
| 5 | 0 | (-0.236, -0.177) | (-0.760, -0.046) | 23 | 15 | 13/13 | 否 |
| 5 | 1 | (-0.394, -0.028) | (-0.178, -0.127) | 22 | 13 | 12/13 | 否 |
| 5 | 2 | (-0.221, -0.153) | (-0.649, -0.064) | 25 | 13 | 11/13 | 否 |
| 5 | 3 | (0.131, -0.110) | (-0.534, -0.111) | 25 | 11 | 10/13 | 否 |
| 5 | 4 | (-0.412, 0.082) | (-0.523, 0.122) | 17 | 6 | 10/13 | 否 |
| 5 | 5 | (-0.363, 0.047) | (-0.333, 0.118) | 12 | 5 | 12/13 | 是 |
| 5 | 6 | (-0.001, 0.012) | (0.265, 0.282) | — | — | 12/13 | — |
| 5 | 7 | (0.338, -0.289) | (0.295, -0.137) | 23 | 10 | 13/13 | 否 |
| 15 | 0 | (-0.236, -0.177) | (-0.760, -0.046) | 28 | 35 | 13/13 | 否 |
| 15 | 1 | (-0.394, -0.028) | (-0.178, -0.127) | — | 18 | 12/13 | 否 |
| 15 | 2 | (-0.221, -0.153) | (-0.649, -0.064) | 25 | 15 | 11/13 | 是 |
| 15 | 3 | (0.131, -0.110) | (-0.534, -0.111) | — | 11 | 10/13 | 是 |
| 15 | 4 | (-0.412, 0.082) | (-0.523, 0.122) | 20 | 6 | 10/13 | 是 |
| 15 | 5 | (-0.363, 0.047) | (-0.333, 0.118) | — | 5 | 12/13 | 是 |
| 15 | 6 | (-0.001, 0.012) | (0.265, 0.282) | — | — | 12/13 | — |
| 15 | 7 | (0.338, -0.289) | (0.295, -0.137) | 24 | 12 | 13/13 | 是 |
| 25 | 0 | (-0.236, -0.177) | (-0.760, -0.046) | 30 | 22 | 13/13 | 是 |
| 25 | 1 | (-0.394, -0.028) | (-0.178, -0.127) | — | 18 | 12/13 | 是 |
| 25 | 2 | (-0.221, -0.153) | (-0.649, -0.064) | 25 | 15 | 11/13 | 是 |
| 25 | 3 | (0.131, -0.110) | (-0.534, -0.111) | — | 11 | 10/13 | 是 |
| 25 | 4 | (-0.412, 0.082) | (-0.523, 0.122) | 20 | 6 | 10/13 | 是 |
| 25 | 5 | (-0.363, 0.047) | (-0.333, 0.118) | 19 | 5 | 12/13 | 是 |
| 25 | 6 | (-0.001, 0.012) | (0.265, 0.282) | 23 | — | 12/13 | — |
| 25 | 7 | (0.338, -0.289) | (0.295, -0.137) | 23 | 12 | 13/13 | 是 |

### 固定保存的首次 CEM 全部轮次：势能组成

对训练前几何闭环首次规划保存的 8 个任务 × 15 轮 × 128 条候选，在同一初始短窗与冻结 LeWM 下重新计算：完整几何路径势能、去掉随机场方向项的欧氏整路径势能，以及只取欧氏末步势能。结果：

| 固定候选集上的统计 | 数值 |
|---|---:|
| 初始 L 方向项 / 完整路径代价，逐轮均值再平均 | 1.28% |
| 去掉方向项、保留欧氏路径项后，120 轮中首选变化 | 1/120 |
| 用欧氏末端项替换完整路径势能后，120 轮中首选变化 | 89/120 |
| 去方向项 / 只留末端项时，前 13 集合与完整势能的平均交集 | 12.90 / 7.68 |
| 完整成本与保存成本的最大绝对差 | 0.0007782 |

所用随机场方向项为 0.5\(\|L^\top(z-g)\|^2\)；中间四步权重各为 0.2、末步权重 1。这里是在**已保存、由完整评分产生的候选池**上重新评分，并非分别重跑 15 轮 CEM 或物理闭环；89/120 也不是 89 个独立任务。记录表明该固定候选范围内欧氏路径项对评分有较大作用，不能单靠这一对照认定完整闭环成功由哪项独立造成。[全部 120 轮记录](INITIAL_FIRST_CEM_DIAGNOSTIC.json) · 复算脚本（原工作区资料）。

### 固定真实前缀的候选结果与评分分解

另取上一轮 ActivityJEPA 第二次规划的 24 个真实前缀，每根固定其 16 个已执行候选；排除前缀已经成功和候选标签不同时包含成功与失败的情形，剩余 17 个混合根。候选来自旧模型的第一轮 CEM，不是全部可行动作；真实后果只是该候选后续 25 步内是否成功。对同一候选潜在预测重评分：

| 固定短窗 | 欧氏终点：成功—失败对排序正确 | 欧氏整路径 | 初始几何整路径 | 初始方向项占路径总代价均值 |
|---|---:|---:|---:|---:|
| 原生真实接收短窗 | 649/819 | 665/819 | 665/819 | 约 1.40% |
| 初始几何接收短窗 | 634/819 | 652/819 | 652/819 | 约 1.35% |

在这 17 个混合根中，初始几何短窗下欧氏整路径与初始几何整路径的首选 17/17 相同。819 是根内候选对数，不是独立回合数。CPU float32 复算的 384 个完整几何评分与此前 GPU 记录最大绝对差约 0.0011444，24 个根首选一致。这是固定前缀、固定候选、事后排序分解，不是重新执行候选或重新规划所得的训练前闭环因果结果。完整逐根评分（原工作区资料） · 复算脚本（原工作区资料）。

#### 17 个混合根：几何事实短窗下逐根评分

表中排序为成功候选成本低于失败候选的配对数；选择指在 16 个候选中选中的编号及其真实成功与否。每根的候选对彼此相关。

| h | episode | 成功候选 / 16 | 欧氏末端正确对 | 欧氏路径正确对 | 几何路径正确对 | 几何路径首选 / 成功 | 随机场占代价 |
|---:|---:|---:|---:|---:|---:|---|---:|
| 5 | 0 | 1/16 | 6/15 | 7/15 | 7/15 | 0 / 否 | 1.98% |
| 5 | 1 | 1/16 | 13/15 | 14/15 | 14/15 | 0 / 否 | 1.21% |
| 5 | 2 | 2/16 | 18/28 | 20/28 | 20/28 | 0 / 否 | 1.11% |
| 5 | 3 | 3/16 | 37/39 | 37/39 | 37/39 | 0 / 是 | 1.29% |
| 5 | 4 | 10/16 | 59/60 | 60/60 | 60/60 | 0 / 是 | 1.40% |
| 5 | 5 | 7/16 | 50/63 | 53/63 | 51/63 | 0 / 是 | 1.01% |
| 5 | 6 | 6/16 | 49/60 | 49/60 | 50/60 | 0 / 是 | 1.02% |
| 5 | 7 | 5/16 | 55/55 | 55/55 | 55/55 | 0 / 是 | 1.10% |
| 15 | 0 | 4/16 | 33/48 | 36/48 | 36/48 | 0 / 否 | 1.74% |
| 15 | 1 | 5/16 | 48/55 | 50/55 | 50/55 | 0 / 是 | 1.34% |
| 15 | 3 | 12/16 | 44/48 | 44/48 | 44/48 | 0 / 是 | 1.56% |
| 15 | 4 | 9/16 | 48/63 | 48/63 | 48/63 | 0 / 是 | 1.52% |
| 15 | 5 | 11/16 | 38/55 | 36/55 | 37/55 | 0 / 是 | 1.08% |
| 15 | 6 | 8/16 | 33/64 | 38/64 | 38/64 | 0 / 是 | 0.83% |
| 15 | 7 | 7/16 | 53/63 | 56/63 | 56/63 | 0 / 是 | 0.88% |
| 25 | 0 | 10/16 | 29/60 | 28/60 | 28/60 | 0 / 否 | 2.33% |
| 25 | 1 | 14/16 | 21/28 | 21/28 | 21/28 | 0 / 是 | 1.60% |

## 数据、目标及比较所允许的结论

- **任务来源。** 8 组起点及目标来自已有作者 PushT 轨迹，分别从轨迹中取起点与约 25 个环境步后的目标。训练排序标签来自既有真实环境分支，不是把未执行候选默认标为失败；每个候选的记录覆盖其后续 25 步。拟合 episode 0–3 与检查 episode 4–7 按整回合隔离，但均属于此前反复使用的开发任务。
- **成功统计。** 初始点后 25 步的目标 RGB 是模型可读取的目标图；相应目标物理状态仅由环境设置与事后计分使用。每步核对原环境 `eval_state` 与独立计算：推手与物块联合位置误差 `<20`，同时物块角度环绕误差 `<π/9`。首达为 50 环境步内第一次满足原环境判据，仍执行到第 50 步；末态为第 50 步成功。“此前已经首达”的根从候选首达排序训练与统计中排除。首达不等同于到达后持续保持。
- **已验证范围。** 两项数学契约、同一场从同化和评分接收梯度、固定候选排序与本地闭环数值均有下文代码和原始数据。各类候选对高度相关，不能作为独立样本计算泛化显著性。
- **未由本轮建立。** 未测完整提案的目标邻域曲率增强、长程可预测性和正交正则；不能将训练前高首达判为随机低秩场本身的因果收益，也不能将训练后闭环变化唯一归因于同化。目标相关的累计状态仍可能影响冻结预测器的输入；未记录的模拟器接触缓存也不能直接核验。

## 文件与执行
- 预定协议（原工作区资料） · 单状态模型（原工作区资料） · 契约（原工作区资料） · 训练脚本（原工作区资料） · 256步日志（原工作区资料） · 训练前后逐根结果（原工作区资料）。
- 闭环脚本（原工作区资料） · 48回合结果与轨迹（原工作区资料） · 同根2×2脚本（原工作区资料） · 2×2逐根分数（原工作区资料） · 真实前缀梯度路径（原工作区资料）。
- 训练过程 PyTorch 报告峰值 allocated 约 152.4 MiB，不代表进程或显卡总显存峰值；训练和闭环在本地 camera 环境 CUDA，设置 75% 上限。数据与环境继承上轮，未恢复的仿真器内部接触缓存不能直接核实。


本目录旧 `write_report.py` 只生成整合前的旧版正文；重新运行会覆盖当前加入复算证据和代码附录的完整报告。

## 代码附录与复用依赖

以下附上本轮模型、训练、评估和三项补充复算的完整代码，便于单独阅读。脚本中的相对路径按当前目录结构解析。LeWM 宿主包装器、短窗、两层旧评估入口的本地源码也附在后文；底层 LeWM 模型与 PushT 环境包未复制进报告。执行仍需要原始任务、轨迹、checkpoint 和既有 Python/CUDA 环境，代码附录本身不包含这些二进制资产。

### geometry.py

```python
"""A single, task-conditioned low-rank field on native LeWM latent coordinates."""
import math
import torch
from torch import nn


class Geometry(nn.Module):
    def __init__(self, dim=192, rank=8):
        super().__init__()
        self.dim, self.rank = dim, rank
        self.field = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, dim * rank))

    def basis(self, z, goal):
        return self.field(torch.cat((z, goal), dim=-1)).unflatten(-1, (self.dim, self.rank)) / math.sqrt(self.dim)

    def receive(self, prior, observed, goal):
        basis = self.basis(prior, goal)
        transpose = basis.transpose(-2, -1)
        small = torch.eye(self.rank, dtype=prior.dtype, device=prior.device) + transpose @ basis
        rhs = transpose @ (observed - prior).unsqueeze(-1)
        return prior + (basis @ torch.linalg.solve(small, rhs)).squeeze(-1)

    def potential(self, z, goal):
        difference = z - goal
        basis = self.basis(z, goal)
        directional = basis.transpose(-2, -1) @ difference.unsqueeze(-1)
        # gamma=0.5; V=0.5*||L^T(z-g)||^2 + gamma*||z-g||^2
        return .5 * (directional.square().sum((-2, -1)) + difference.square().sum(-1))

    def trajectory_cost(self, prediction, goal):
        energy = self.potential(prediction, goal.unsqueeze(-2).expand_as(prediction))
        # eta=1/5, matching the five original model-action blocks.
        return .2 * energy[..., :-1].sum(-1) + energy[..., -1]
```

### test_geometry.py

```python
import torch
from geometry import Geometry


def test_exact_quadratic_minimum_and_zero_innovation():
    torch.manual_seed(0)
    m = Geometry(dim=8, rank=3).double()
    p, s, g = [torch.randn(4, 8, dtype=torch.float64) for _ in range(3)]
    L = m.basis(p, g)
    eye = torch.eye(8, dtype=p.dtype)
    M = L @ L.transpose(-1, -2)
    direct = torch.linalg.solve(eye + M, (p + (M @ s[..., None]).squeeze(-1))[..., None]).squeeze(-1)
    torch.testing.assert_close(m.receive(p, s, g), direct)
    torch.testing.assert_close(m.receive(p, p, g), p, rtol=0, atol=0)


def test_gain_spectrum_and_potential():
    m = Geometry(dim=8, rank=3).double()
    p, g = torch.randn(2, 8, dtype=torch.float64), torch.randn(2, 8, dtype=torch.float64)
    L = m.basis(p, g)
    eig = torch.linalg.eigvalsh(L @ torch.linalg.solve(torch.eye(3, dtype=p.dtype) + L.transpose(-1, -2) @ L, L.transpose(-1, -2)))
    assert eig.min() > -1e-12 and eig.max() < 1
    torch.testing.assert_close(m.potential(g, g), torch.zeros(2, dtype=p.dtype), atol=0, rtol=0)
    assert torch.isfinite(m.trajectory_cost(torch.randn(2, 5, 8, dtype=p.dtype), g)).all()
```

### train_geometry.py

```python
"""Fit one field on recorded same-root PushT counterfactual outcomes."""
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from geometry import Geometry

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
OLD = WORK / 'activity_jepa_work_rollout_pusht_20261205'
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(OLD / 'pusht_mini'))
import run_evaluation as baseline
from lewm_context import LatentContext
from gile_lewm import make_host


def rows(host, device):
    truth = json.loads((OLD / 'amplify_10' / 'FIXED_16_PHYSICAL.json').read_text(encoding='utf8'))
    tasks = baseline.previous.tasks_from_file()
    result = []
    for root in truth['roots']:
        ep, h = root['episode'], root['interval']
        folder = OLD / 'pusht_mini' / 'evaluation' / f'r{h:02d}_trained_activity_episode{ep:02d}'
        images = [np.asarray(Image.open(folder / f'raw_{i:03d}.png').convert('RGB')) for i in range(0, h + 1, 5)]
        with torch.no_grad():
            obs = host.encode_rgb(np.stack(images)).detach()
            goal = host.encode_rgb(tasks[ep]['rgb'][-1:]).detach()
        blocks = [json.loads(x) for x in (folder / 'BLOCKS.jsonl').read_text(encoding='utf8').splitlines()]
        actions = [torch.tensor(x['executed_normalized'], device=device, dtype=obs.dtype) for x in blocks[:h//5]]
        with np.load(folder / 'search_01.npz') as file:
            candidates = torch.as_tensor(file['normalized_actions'][0, :16].copy(), device=device, dtype=obs.dtype)
        data = root['candidates']
        labels = torch.tensor([x['first_success_offset'] is not None for x in data], device=device)
        result.append(dict(episode=ep, interval=h, obs=obs, goal=goal, actions=actions,
                           candidates=candidates, labels=labels, prefix_hit=bool(data[0]['prefix_hit'])))
    return result


def predict(model, host, row):
    obs, goal = row['obs'], row['goal']
    ctx = LatentContext.start(obs[:1], host.history_length)
    gains, errors = [], []
    for index, action in enumerate(row['actions']):
        prior = ctx.prior(action, host.predict)
        received = model.receive(prior, obs[index+1:index+2], goal)
        gains.append((received-prior).square().mean().sqrt())
        errors.append((obs[index+1:index+2]-prior).square().mean().sqrt())
        ctx = ctx.commit(action, received)
    plans = row['candidates']
    predicted = ctx.repeat_interleave(len(plans)).rollout(plans, host.predict)
    expanded_goal = goal.expand(len(plans), -1)
    return model.trajectory_cost(predicted, expanded_goal), gains, errors


def measure(model, host, data):
    summary = []
    with torch.no_grad():
        for row in data:
            score, gains, errors = predict(model, host, row)
            labels = row['labels']
            valid = not row['prefix_hit'] and bool(labels.any()) and bool((~labels).any())
            pos, neg = score[labels], score[~labels]
            pairs = int(pos.numel() * neg.numel()) if valid else 0
            good = int((pos[:, None] < neg[None, :]).sum()) if valid else 0
            summary.append(dict(episode=row['episode'], interval=row['interval'], prefix_hit=row['prefix_hit'],
                successful=int(labels.sum()), pairs=pairs, correct_pairs=good,
                scores=score.cpu().tolist(), gain_rms=[float(v) for v in gains],
                innovation_rms=[float(v) for v in errors], selected_index=int(score.argmin()),
                selected_success=bool(labels[score.argmin()])))
    return summary


def main():
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('fixed local GPU protocol requires CUDA')
    torch.cuda.set_per_process_memory_fraction(.75)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    rng = random.Random(0)
    host = make_host('pusht', 'cuda').eval().requires_grad_(False)
    model = Geometry().to('cuda')
    data = rows(host, 'cuda')
    fit = [x for x in data if x['episode'] < 4 and not x['prefix_hit'] and bool(x['labels'].any()) and bool((~x['labels']).any())]
    if not fit:
        raise ValueError('No eligible root has real successful and failed candidates')
    baseline_results = measure(model, host, data)
    torch.save({'state':model.state_dict(), 'dim':192, 'rank':8, 'steps':0}, HERE/'INITIAL.pt')
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    with (HERE/'TRAIN.jsonl').open('x', encoding='utf8') as log:
        for step in range(1,257):
            row = rng.choice(fit)
            scores, gains, errors = predict(model, host, row)
            pos, neg = scores[row['labels']], scores[~row['labels']]
            loss = F.softplus(pos[:,None] - neg[None,:]).mean()
            if not torch.isfinite(loss): raise FloatingPointError('nonfinite ranking loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(norm): raise FloatingPointError('nonfinite gradients')
            opt.step()
            record = dict(step=step, episode=row['episode'], interval=row['interval'], loss=float(loss),
                          grad_norm=float(norm), gain_rms=[float(x.detach()) for x in gains],
                          innovation_rms=[float(x.detach()) for x in errors],
                          cuda_peak_allocated=torch.cuda.max_memory_allocated())
            log.write(json.dumps(record, allow_nan=False)+'\n'); log.flush()
            if step in (1,64,128,192,256): print(json.dumps(record), flush=True)
    torch.save({'state':model.state_dict(), 'dim':192, 'rank':8, 'steps':256}, HERE/'FINAL.pt')
    result=dict(status='COMPLETED', fit_roots=[(x['episode'],x['interval']) for x in fit],
                before=baseline_results, after=measure(model,host,data),
                cuda_peak_allocated=torch.cuda.max_memory_allocated())
    (HERE/'TRAIN_RESULT.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps({'status':'COMPLETED','fit_roots':result['fit_roots']}),flush=True)

if __name__ == '__main__': main()
```

### evaluate_geometry.py

```python
"""Closed-loop comparison of the initial and fitted field on the fixed panel."""
import json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from geometry import Geometry

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
OLD=WORK/'activity_jepa_work_rollout_pusht_20261205'
sys.path.insert(0,str(WORK))
sys.path.insert(0,str(OLD/'pusht_mini'))
import run_evaluation as previous
from gile_lewm import make_host
from lewm_context import LatentContext


def plan(model,host,ctx,goal,generator,warm):
    mean=goal.new_zeros((5,host.action_dim))
    if warm is not None: mean[:len(warm)]=warm
    scale=torch.ones_like(mean)
    all_a,all_c=[],[]
    for _ in range(15):
        noise=torch.randn((128,5,host.action_dim),generator=generator,dtype=goal.dtype)
        candidates=noise.to(goal.device)*scale+mean
        candidates[0]=mean
        prediction=ctx.repeat_interleave(128).rollout(candidates,host.predict)
        cost=model.trajectory_cost(prediction,goal.expand(128,-1))
        if not torch.isfinite(cost).all(): raise FloatingPointError('CEM cost')
        elite=candidates[torch.topk(cost,13,largest=False).indices]
        all_a.append(candidates.cpu().numpy()); all_c.append(cost.cpu().numpy())
        mean,scale=elite.mean(0),elite.std(0,correction=0)
    return mean,np.stack(all_a),np.stack(all_c)


@torch.no_grad()
def run(PushT,host,model,task,arm,h,output):
    folder=output/f'r{h:02d}_{arm}_episode{task["episode"]:02d}'
    folder.mkdir()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    generator=torch.Generator(device='cpu').manual_seed(0)
    env,image=previous.previous.reset_task(PushT,task)
    goal=host.encode_rgb(task['rgb'][-1:]); goal_state=task['state'][25]
    observed=host.encode_rgb(image[None]); ctx=LatentContext.start(observed,host.history_length)
    Image.fromarray(image).save(folder/'raw_000.png')
    states=[env._get_obs().copy()]; commands=[]; successes=[]; first=None; warm=None; replans=0
    begin=time.perf_counter()
    try:
        with (folder/'BLOCKS.jsonl').open('x',encoding='utf8') as journal:
            while len(commands)<50:
                chosen,cands,costs=plan(model,host,ctx,goal,generator,warm)
                np.savez_compressed(folder/f'search_{replans:02d}.npz',normalized_actions=cands,costs=costs,selected=chosen.cpu().numpy())
                replans+=1
                blocks=min(h//5,(50-len(commands))//5)
                for i in range(blocks):
                    action=chosen[i:i+1]
                    prior=ctx.prior(action,host.predict)
                    for command in host.unpack_actions(action)[0].cpu().numpy():
                        _,_,terminated,truncated,_=env.step(command)
                        current=env._get_obs().copy(); assessed=previous.previous.success_record(env,goal_state,current)
                        if bool(terminated)!=assessed['success'] or truncated: raise AssertionError('success mismatch')
                        commands.append(command.copy()); states.append(current); successes.append(assessed['success'])
                        if assessed['success'] and first is None: first=len(commands)
                    image=previous.read_rgb(env); observed=host.encode_rgb(image[None])
                    received=model.receive(prior,observed,goal)
                    err=observed-prior; correction=received-prior
                    basis=model.basis(prior,goal); u,s,_=torch.linalg.svd(basis,full_matrices=False)
                    inspan=u@(u.transpose(-1,-2)@err.unsqueeze(-1))
                    ctx=ctx.commit(action,received)
                    if not torch.isfinite(ctx.states).all(): raise FloatingPointError('nonfinite context')
                    row=dict(raw_step=len(commands),executed_normalized=action.cpu().tolist(),
                        innovation_rms=float(err.square().mean().sqrt()), correction_rms=float(correction.square().mean().sqrt()),
                        in_span_innovation_fraction=float(inspan.square().sum()/err.square().sum().clamp_min(1e-30)),
                        gain_eigen_min=float((s.square()/(1+s.square())).min()),
                        gain_eigen_max=float((s.square()/(1+s.square())).max()),**assessed)
                    journal.write(json.dumps(row,allow_nan=False)+'\n'); journal.flush()
                    Image.fromarray(image).save(folder/f'raw_{len(commands):03d}.png')
                warm=chosen[blocks:].detach()
        np.savez_compressed(folder/'ACTUAL_TRACE.npz',states=np.asarray(states),relative_commands=np.asarray(commands),raw_success=np.asarray(successes))
        result=dict(arm=arm,episode=task['episode'],interval=h,first_success=first,
                    final_success=bool(successes[-1]),continuous=first is not None and all(successes[first-1:]),
                    replans=replans,raw_steps=len(commands),seconds=time.perf_counter()-begin)
        (folder/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf8')
        print(json.dumps(result),flush=True); return result
    finally: env.close()


def main():
    torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(.75)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    PushT=previous.previous.load_environment_class(); tasks=previous.previous.tasks_from_file()
    host=make_host('pusht','cuda').eval().requires_grad_(False)
    models={}
    for arm in ('initial','trained'):
        saved=torch.load(HERE/('INITIAL.pt' if arm=='initial' else 'FINAL.pt'),map_location='cuda',weights_only=False)
        m=Geometry().to('cuda'); m.load_state_dict(saved['state']); models[arm]=m.eval().requires_grad_(False)
    output=HERE/'evaluation'; output.mkdir(exist_ok=False)
    rows=[]
    for h in (5,15,25):
        for task in tasks:
            for arm,model in models.items(): rows.append(run(PushT,host,model,task,arm,h,output))
    summaries=[]
    for h in (5,15,25):
        for arm in models:
            vals=[r for r in rows if r['interval']==h and r['arm']==arm]
            summaries.append(dict(h=h,arm=arm,n=len(vals),first=sum(r['first_success'] is not None for r in vals),
                                  final=sum(r['final_success'] for r in vals),continuous=sum(r['continuous'] for r in vals),
                                  heldout_first=sum(r['first_success'] is not None for r in vals if r['episode']>=4)))
    (output/'RESULT.json').write_text(json.dumps(dict(status='COMPLETED',summary=summaries,results=rows),indent=2),encoding='utf8')
    print(json.dumps(summaries),flush=True)

if __name__=='__main__': main()
```

### fixed_root_factorial.py

```python
"""Same candidate physical labels: native vs assimilated context, native vs field scoring."""
import json
from pathlib import Path
import torch
from train_geometry import rows, make_host, LatentContext
from geometry import Geometry

HERE=Path(__file__).resolve().parent


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    host=make_host('pusht','cpu').eval().requires_grad_(False)
    saved=torch.load(HERE/'FINAL.pt',map_location='cpu',weights_only=False)
    model=Geometry().eval().requires_grad_(False); model.load_state_dict(saved['state'])
    data=rows(host,'cpu'); results=[]
    for row in data:
        contexts={x:LatentContext.start(row['obs'][:1],host.history_length) for x in ('native','geometry')}
        for i,a in enumerate(row['actions']):
            o=row['obs'][i+1:i+2]
            contexts['native']=contexts['native'].commit(a,o)
            c=contexts['geometry']; p=c.prior(a,host.predict)
            contexts['geometry']=c.commit(a,model.receive(p,o,row['goal']))
        scores={}
        for name,ctx in contexts.items():
            prediction=ctx.repeat_interleave(16).rollout(row['candidates'],host.predict)
            d=prediction[:,-1]-row['goal']
            scores[name+'_native']=d.square().sum(-1)
            scores[name+'_geometry']=model.trajectory_cost(prediction,row['goal'].expand(16,-1))
        labels=row['labels']; mixed=bool(labels.any() and (~labels).any())
        for name,score in scores.items():
            pos,neg=score[labels],score[~labels]; idx=int(score.argmin())
            results.append(dict(episode=row['episode'],interval=row['interval'],arm=name,
                prefix_hit=row['prefix_hit'],mixed=mixed,selected=idx,selected_success=bool(labels[idx]),
                successful=int(labels.sum()),pairs=int(pos.numel()*neg.numel()),
                correct_pairs=int((pos[:,None]<neg[None,:]).sum()),scores=score.tolist()))
    summary=[]
    for split in ('fit','check'):
        for arm in ('native_native','native_geometry','geometry_native','geometry_geometry'):
            vals=[r for r in results if r['arm']==arm and ((r['episode']<4)==(split=='fit')) and not r['prefix_hit']]
            m=[r for r in vals if r['mixed']]
            summary.append(dict(split=split,arm=arm,eligible_roots=len(vals),mixed=len(m),
                missed=sum(not r['selected_success'] for r in m),
                correct_pairs=sum(r['correct_pairs'] for r in vals),pairs=sum(r['pairs'] for r in vals)))
    (HERE/'FACTORIAL_16.json').write_text(json.dumps(dict(status='COMPLETED',summary=summary,rows=results),indent=2),encoding='utf8')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
```

### check_gradient_paths.py

```python
"""Test gradients of one real-prefix ranking through assimilation and potential."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from train_geometry import make_host, rows, predict
from geometry import Geometry

HERE=Path(__file__).resolve().parent
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.75)
host=make_host('pusht','cuda').eval().requires_grad_(False)
saved=torch.load(HERE/'FINAL.pt',map_location='cuda',weights_only=False)
model=Geometry().to('cuda');model.load_state_dict(saved['state'])
row=next(x for x in rows(host,'cuda') if x['episode']==0 and x['interval']==5)
outputs=[]
def hook(module,arguments,output):
    outputs.append(output)
handle=model.field.register_forward_hook(hook)
score,_,_=predict(model,host,row)
loss=F.softplus(score[row['labels']][:,None]-score[~row['labels']][None,:]).mean()
gradients=torch.autograd.grad(loss,outputs,allow_unused=True)
handle.remove()
out=dict(episode=0,interval=5,loss=float(loss),basis_invocations=len(outputs),
    first_assimilation_field_output_grad_norm=float(gradients[0].norm()),
    scoring_field_output_grad_norm=float(gradients[-1].norm()),
    notes='first output forms real-prefix K; last output forms all candidate V. Both share model.field parameters.')
if out['first_assimilation_field_output_grad_norm']<=0 or out['scoring_field_output_grad_norm']<=0:
    raise AssertionError('expected both field paths to reach the real-ranking loss')
(HERE/'GRADIENT_PATHS.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print(json.dumps(out),flush=True)
```

### audit_initial_vs_native.py

```python
"""Recompute same-task first-search comparisons from saved rollouts; no model evaluation."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
GEOMETRY = HERE / 'evaluation'
NATIVE = HERE.parent / 'activity_jepa_work_rollout_pusht_20261205' / 'pusht_mini' / 'evaluation'
geometry_result = json.loads((GEOMETRY / 'RESULT.json').read_text(encoding='utf-8'))
rows = []
for h in (5, 15, 25):
    for episode in range(8):
        gpath = GEOMETRY / f'r{h:02d}_initial_episode{episode:02d}'
        npath = NATIVE / f'r{h:02d}_native_lewm_episode{episode:02d}'
        gr = next(x for x in geometry_result['results'] if x['arm'] == 'initial'
                  and x['interval'] == h and x['episode'] == episode)
        nr = json.loads((npath / 'RESULT.json').read_text(encoding='utf-8'))
        with np.load(gpath / 'search_00.npz') as g, np.load(npath / 'search_00.npz') as n:
            same_candidates = bool(np.array_equal(g['normalized_actions'][0], n['normalized_actions'][0]))
            go = np.argsort(g['costs'][0], kind='stable')
            no = np.argsort(n['native_costs'][0], kind='stable')
            rank_correlation = float(np.corrcoef(np.argsort(go), np.argsort(no))[0, 1])
            top13 = len(set(go[:13]) & set(no[:13]))
            best_g, best_n = int(go[0]), int(no[0])
        with np.load(gpath / 'ACTUAL_TRACE.npz') as g, np.load(npath / 'ACTUAL_TRACE.npz') as n:
            diffs = np.max(np.abs(g['relative_commands'] - n['relative_commands']), axis=1)
            indices = np.flatnonzero(diffs > 1e-6)
            first_difference = int(indices[0] + 1) if len(indices) else None
            start_state_diff = float(np.max(np.abs(g['states'][0] - n['states'][0])))
            action_g = g['relative_commands'][0].tolist()
            action_n = n['relative_commands'][0].tolist()
        rgb_equal = bool(np.array_equal(np.asarray(Image.open(gpath / 'raw_000.png')),
                                        np.asarray(Image.open(npath / 'raw_000.png'))))
        hit_g = gr['first_success']
        rows.append(dict(interval=h, episode=episode, initial_rgb_equal=rgb_equal,
                         initial_recorded_state_max_abs_diff=start_state_diff,
                         initial_candidates_equal=same_candidates,
                         initial_cost_rank_spearman=rank_correlation,
                         initial_top13_intersection=top13, initial_best_geometry=best_g,
                         initial_best_native=best_n, first_action_difference=first_difference,
                         first_action_geometry=action_g, first_action_native=action_n,
                         geometry_first_success=hit_g,
                         native_first_success=nr['first_success_raw_step'],
                         geometry_first_success_during_initial_plan=(hit_g is not None and hit_g <= h)))
result = dict(status='COMPLETED', source='saved states, actions and CEM scores; no new rollouts',
              definition='first initial plan executes h raw steps, while factual receives may happen every 5 steps; no replanning occurs during that initial plan',
              caveats='score ranks on 128 fixed first-iteration candidates, not 15-iteration search; simulator unrecorded contact caches cannot be verified; data is related development episodes',
              rows=rows)
(HERE / 'INITIAL_VS_NATIVE.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
print(json.dumps({'rows':len(rows), 'same_candidates':sum(x['initial_candidates_equal'] for x in rows),
                  'same_initial_rgb':sum(x['initial_rgb_equal'] for x in rows),
                  'first_hits_during_initial_plan':{str(h):sum(x['geometry_first_success_during_initial_plan'] for x in rows if x['interval']==h) for h in (5,15,25)}}, ensure_ascii=False))
```

### audit_initial_geometry_score.py

```python
"""Re-score recorded same-root candidates with initial field; no environment steps."""
import json
import statistics
from pathlib import Path
import torch
from train_geometry import rows, make_host, LatentContext
from geometry import Geometry


@torch.no_grad()
def main():
    here = Path(__file__).resolve().parent
    torch.set_num_threads(2)
    host = make_host('pusht', 'cpu').eval().requires_grad_(False)
    model = Geometry().eval().requires_grad_(False)
    model.load_state_dict(torch.load(here/'INITIAL.pt', map_location='cpu', weights_only=False)['state'])
    data = rows(host, 'cpu')
    output = []
    for row in data:
        contexts = {name: LatentContext.start(row['obs'][:1], host.history_length)
                    for name in ('native', 'geometry')}
        for i, action in enumerate(row['actions']):
            obs = row['obs'][i+1:i+2]
            contexts['native'] = contexts['native'].commit(action, obs)
            ctx = contexts['geometry']
            prior = ctx.prior(action, host.predict)
            contexts['geometry'] = ctx.commit(action, model.receive(prior, obs, row['goal']))
        for name, ctx in contexts.items():
            prediction = ctx.repeat_interleave(16).rollout(row['candidates'], host.predict)
            goal = row['goal'].expand(16, -1).unsqueeze(-2).expand_as(prediction)
            diff = prediction - goal
            basis = model.basis(prediction, goal)
            base = .5*diff.square().sum(-1)
            directional = .5*(basis.transpose(-2, -1)@diff.unsqueeze(-1)).square().sum((-2, -1))
            weights = torch.tensor([.2, .2, .2, .2, 1.])
            base_path = (base*weights).sum(-1)
            direction_path = (directional*weights).sum(-1)
            scores = {'native_terminal': base[:, -1], 'euclidean_path': base_path,
                      'geometry_terminal': base[:, -1] + directional[:, -1],
                      'geometry_path': base_path + direction_path}
            labels = row['labels']
            score_records = {}
            for key, score in scores.items():
                yes, no = score[labels], score[~labels]
                score_records[key] = dict(selected=int(score.argmin()),
                    selected_success=bool(labels[score.argmin()]),
                    correct_pairs=int((yes[:,None] < no[None,:]).sum()),
                    pairs=int(yes.numel()*no.numel()), scores=score.tolist())
            output.append(dict(episode=row['episode'], interval=row['interval'], context=name,
                prefix_hit=row['prefix_hit'], mixed=bool(labels.any() and (~labels).any()),
                success_count=int(labels.sum()),
                directional_total_fraction_mean=float((direction_path/(base_path+direction_path)).mean()),
                intermediate_base_to_terminal_ratio_mean=float(((base_path-base[:, -1])/base[:, -1]).mean()),
                scores=score_records))
    summary=[]
    for context in ('native','geometry'):
        for split in ('all','fit','check'):
            selected=[r for r in output if r['context']==context and r['mixed'] and not r['prefix_hit']
                and (split=='all' or ((r['episode']<4)==(split=='fit')))]
            item=dict(context=context, split=split, roots=len(selected),
                directional_total_fraction_mean=statistics.mean(r['directional_total_fraction_mean'] for r in selected),
                intermediate_base_to_terminal_ratio_mean=statistics.mean(r['intermediate_base_to_terminal_ratio_mean'] for r in selected),
                scoring={})
            for score in ('native_terminal','euclidean_path','geometry_terminal','geometry_path'):
                item['scoring'][score]=dict(correct_pairs=sum(r['scores'][score]['correct_pairs'] for r in selected),
                    pairs=sum(r['scores'][score]['pairs'] for r in selected),
                    changed_top_vs_terminal=sum(r['scores'][score]['selected']!=r['scores']['native_terminal']['selected'] for r in selected),
                    changed_top_vs_euclidean_path=sum(r['scores'][score]['selected']!=r['scores']['euclidean_path']['selected'] for r in selected),
                    missed_success=sum(not r['scores'][score]['selected_success'] for r in selected))
            summary.append(item)
    result=dict(status='COMPLETED', device='cpu', dtype='float32', protocol='Same saved real prefix, fixed 16 recorded candidates and labels; no new environment steps. Original root precedes the old ActivityJEPA second replan. Models rescore same candidate predictions with initial Geometry field. Ranks are not closed-loop ablations.',summary=summary,roots=output)
    (here/'INITIAL_SCORE_DIAGNOSTIC.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
```

### audit_initial_first_cem.py

```python
"""Decompose initial geometry scores on the original saved first CEM searches."""
import json
import numpy as np
import torch
from pathlib import Path
from geometry import Geometry
from train_geometry import rows, make_host, LatentContext


@torch.no_grad()
def main():
    here = Path(__file__).resolve().parent
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.5)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    host = make_host('pusht', 'cuda').eval().requires_grad_(False)
    model = Geometry().to('cuda').eval().requires_grad_(False)
    model.load_state_dict(torch.load(here/'INITIAL.pt', map_location='cuda', weights_only=False)['state'])
    data = [x for x in rows(host, 'cuda') if x['interval']==5]
    results = []
    for row in data:
        folder = here/'evaluation'/f"r05_initial_episode{row['episode']:02d}"
        with np.load(folder/'search_00.npz') as datafile:
            candidates = datafile['normalized_actions'].copy()
            recorded_costs = datafile['costs'].copy()
        ctx = LatentContext.start(row['obs'][:1], host.history_length)
        goal = row['goal']
        for i in range(15):
            plans = torch.as_tensor(candidates[i], device='cuda')
            pred = ctx.repeat_interleave(128).rollout(plans, host.predict)
            g = goal.expand(128, -1).unsqueeze(-2).expand_as(pred)
            d = pred-g
            L = model.basis(pred,g)
            base = .5*d.square().sum(-1)
            field = .5*(L.transpose(-2,-1)@d.unsqueeze(-1)).square().sum((-2,-1))
            weights = torch.tensor([.2,.2,.2,.2,1.], device='cuda')
            euclidean = (base*weights).sum(-1)
            directional = (field*weights).sum(-1)
            complete = euclidean + directional
            full_best = torch.topk(complete,13,largest=False).indices
            path_best = torch.topk(euclidean,13,largest=False).indices
            term_best = torch.topk(base[:,-1],13,largest=False).indices
            results.append(dict(episode=row['episode'],round=i, path_top=int(euclidean.argmin()),
                full_top=int(complete.argmin()), terminal_top=int(base[:,-1].argmin()),
                path_elite_intersection=len(set(full_best.tolist())&set(path_best.tolist())),
                terminal_elite_intersection=len(set(full_best.tolist())&set(term_best.tolist())),
                random_directional_fraction_mean=float((directional/complete).mean()),
                intermediate_base_to_terminal_mean=float(((euclidean-base[:,-1])/base[:,-1]).mean()),
                stored_cost_max_diff=float((complete-torch.tensor(recorded_costs[i],device='cuda')).abs().max())))
    summary=dict(total_rounds=len(results),episode_count=len(data),
        directional_fraction_mean=sum(x['random_directional_fraction_mean'] for x in results)/len(results),
        intermediate_base_to_terminal_mean=sum(x['intermediate_base_to_terminal_mean'] for x in results)/len(results),
        full_vs_path_top_changes=sum(x['path_top']!=x['full_top'] for x in results),
        full_vs_terminal_top_changes=sum(x['terminal_top']!=x['full_top'] for x in results),
        full_vs_path_elite_mean=sum(x['path_elite_intersection'] for x in results)/len(results),
        full_vs_terminal_elite_mean=sum(x['terminal_elite_intersection'] for x in results)/len(results),
        stored_cost_max_diff=max(x['stored_cost_max_diff'] for x in results))
    (here/'INITIAL_FIRST_CEM_DIAGNOSTIC.json').write_text(json.dumps(dict(summary=summary, rounds=results),indent=2),encoding='utf-8')
    print(json.dumps(summary))

if __name__=='__main__':
    main()
```


## 原生宿主与环境适配代码

以下附上四个本轮直接或间接导入的本地文件。两个 `run_evaluation.py` 属于不同目录，不应合并；其继续调用的 LeWM 主仓库、`lewm_host.py`、环境包及 checkpoint 仍是外部依赖。

### 原生短窗 lewm_context.py

```python
# Shared native LeWM action/context alignment for physical and private trajectories.
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor


Predict = Callable[[Tensor, Tensor], Tensor]


@dataclass(frozen=True)
class LatentContext:
    """Committed tokens and actions linking adjacent tokens, oldest first."""
    states: Tensor
    actions: Tensor | None
    history_size: int

    @classmethod
    def start(cls, first: Tensor, history_size: int = 3) -> LatentContext:
        if first.ndim != 2 or not isinstance(history_size, int) or history_size < 1:
            raise ValueError("need batched initial embeddings and a positive history_size")
        return cls(first[:, None], None, history_size)

    @property
    def current(self) -> Tensor:
        return self.states[:, -1]

    def _append_action(self, action: Tensor) -> Tensor:
        if action.ndim != 2 or action.shape[0] != self.states.shape[0]:
            raise ValueError("need one action block per batch row")
        return action[:, None] if self.actions is None else torch.cat((self.actions, action[:, None]), 1)

    def prior(self, action: Tensor, predict: Predict) -> Tensor:
        result = predict(self.states, self._append_action(action))
        if result.shape != self.current.shape:
            raise ValueError("predict must return the last prediction with shape [batch, dim]")
        return result

    def commit(self, action: Tensor, state: Tensor) -> LatentContext:
        if state.shape != self.current.shape:
            raise ValueError("new token must match current token shape")
        states = torch.cat((self.states, state[:, None]), 1)[:, -self.history_size:]
        actions = self._append_action(action)
        return LatentContext(states, actions[:, actions.shape[1] - (states.shape[1] - 1):], self.history_size)

    def repeat_interleave(self, n: int) -> LatentContext:
        actions = None if self.actions is None else self.actions.repeat_interleave(n, dim=0)
        return LatentContext(self.states.repeat_interleave(n, dim=0), actions, self.history_size)

    def rollout(self, actions: Tensor, predict: Predict) -> Tensor:
        if actions.ndim != 3 or actions.shape[1] < 1:
            raise ValueError("need at least one candidate action block per batch row")
        branch = self
        predictions = []
        for action in actions.unbind(1):
            state = branch.prior(action, predict)
            predictions.append(state)
            branch = branch.commit(action, state)
        return torch.stack(predictions, dim=1)
```

### LeWM 包装 gile_lewm.py

```python
"""Frozen native LeWM calls shared by GILE training and closed-loop evaluation."""
import importlib.util
import json

import torch
from torch import nn
from torchvision.transforms.functional import resize
from torchvision.transforms import InterpolationMode

from lewm_host import ACTION_BLOCK, ACTION_MEAN, ACTION_STD, ASSETS, AUTHOR_SOURCE, ROOT


class FrozenLeWM(nn.Module):
    frameskip = ACTION_BLOCK
    action_dim = 2 * ACTION_BLOCK

    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        _, self.history_length, self.latent_dim = model.predictor.pos_embedding.shape
        device = next(model.parameters()).device
        self.register_buffer("action_mean", torch.tensor(mean, device=device, dtype=torch.float32))
        self.register_buffer("action_std", torch.tensor(std, device=device, dtype=torch.float32))
        self.eval()

    @torch.no_grad()
    def encode_rgb(self, images):
        """Native float/ImageNet normalization and resize, followed by projected CLS."""
        pixels = torch.as_tensor(images, device=self.action_mean.device)
        if pixels.ndim != 4 or pixels.shape[-1] != 3 or pixels.dtype != torch.uint8:
            raise ValueError("Expected uint8 [N,H,W,3] RGB observations")
        pixels = pixels.permute(0, 3, 1, 2).float().div(255)
        mean = pixels.new_tensor((.485, .456, .406))[None, :, None, None]
        std = pixels.new_tensor((.229, .224, .225))[None, :, None, None]
        pixels = resize((pixels-mean)/std, 224, interpolation=InterpolationMode.BILINEAR, antialias=True)
        return self.model.encode({"pixels": pixels[:, None]})["emb"][:, 0]

    def pack_actions(self, raw):
        raw = torch.as_tensor(raw, device=self.action_mean.device, dtype=self.action_mean.dtype)
        if raw.ndim < 3 or raw.shape[-2:] != (self.frameskip, 2):
            raise ValueError("Expected [...,frameskip,2] raw environment controls")
        return ((raw - self.action_mean) / self.action_std).flatten(-2)

    def unpack_actions(self, packed):
        if packed.shape[-1] != self.action_dim:
            raise ValueError("Expected ten normalized primitive-action coordinates")
        return packed.unflatten(-1, (self.frameskip, 2))*self.action_std + self.action_mean

    def predict(self, states, actions):
        """Preserve derivatives to the input states of the frozen predictor."""
        if (states.ndim != 3 or actions.ndim != 3 or states.shape[:2] != actions.shape[:2]
                or states.shape[-1] != self.latent_dim or actions.shape[-1] != self.action_dim
                or not 1 <= states.shape[1] <= self.history_length):
            raise ValueError("Expected aligned native latent/action windows [B,T,D] and [B,T,A]")
        return self.model.predict(states, self.model.action_encoder(actions))[:, -1]


def make_host(task: str, device: str):
    if task == "pusht":
        model_dir = ASSETS / "model"
        mean, std = ACTION_MEAN, ACTION_STD
    elif task == "tworoom":
        model_dir = ROOT / "runs/prbd_official_protocols_20261119/tworoom"
        stats = json.loads((model_dir / "action_statistics.json").read_text(encoding="utf-8"))
        mean, std = stats["mean"], stats["std_sample_correction_1"]
    else:
        raise ValueError(f"Unknown LeWM task: {task}")
    spec = importlib.util.spec_from_file_location("gile_lewm_loader", ASSETS / "prepare_assets.py")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    model = loader.load_model(device, source=AUTHOR_SOURCE, model_dir=model_dir)
    return FrozenLeWM(model, mean, std)
```

### 上轮工作态实验入口 activity_jepa_work_rollout_pusht_20261205/pusht_mini/run_evaluation.py

```python
"""Evaluate the current ActivityJEPA rollout on the fixed PushT development panel."""

import argparse
import importlib.util
import json
import random
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1] / "activity_jepa_convex_pusht_20261205" / "pusht_mini"
spec = importlib.util.spec_from_file_location("previous_pusht_evaluation", PREVIOUS / "run_evaluation.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)

import numpy as np
from PIL import Image
import torch

ARMS = ("native_lewm", "trained_activity", "seed_work_at_plan", "swapped_goal_at_plan")
INTERVALS = (5, 15, 25)
HORIZON, BUDGET, ACTION_BLOCK = 5, 50, 5
SAMPLES, ITERATIONS, ELITES = 128, 15, 13


def state_values(state, arm):
    family = "native_lewm" if arm == "native_lewm" else "trained_activity"
    return previous.state_values(state, family)


def assert_readonly(before, state, arm):
    family = "native_lewm" if arm == "native_lewm" else "trained_activity"
    previous.assert_readonly(before, state, family)


def private_predictions(host, core, state, arm, actions, goal, swapped_goal):
    if arm == "native_lewm":
        return state.repeat_interleave(len(actions)).rollout(actions, host.predict)
    if arm == "seed_work_at_plan":
        state = state._replace(work=core.seed.expand_as(state.work))
    conditioning_goal = swapped_goal if arm == "swapped_goal_at_plan" else goal
    return core.rollout(state, actions[None], conditioning_goal, host.predict)[0]


def candidate_audit(host, core, state, candidates, goal, swapped_goal, full_predictions, full_costs):
    """Compare the exact same candidates with their root and goal score fixed."""
    results = {}
    order = torch.argsort(full_costs, stable=True)
    for arm in ARMS[2:]:
        prediction = private_predictions(host, core, state, arm, candidates, goal, swapped_goal)
        cost = previous.native_cost(host, prediction, goal)
        if not torch.isfinite(cost).all():
            raise FloatingPointError("Nonfinite candidate cost in the fixed-root audit")
        other_order = torch.argsort(cost, stable=True)
        results[arm] = dict(
            costs=cost.cpu().tolist(),
            prediction_difference_rms_per_step=(prediction-full_predictions).square().mean((0, 2)).sqrt().cpu().tolist(),
            cost_difference_rms=float((cost-full_costs).square().mean().sqrt()),
            top13_intersection=int(torch.isin(order[:ELITES], other_order[:ELITES]).sum()),
            same_best_candidate=bool(order[0] == other_order[0]),
            best_candidate_index=int(other_order[0]),
        )
    return dict(full_costs=full_costs.cpu().tolist(), full_best_candidate_index=int(order[0]), interventions=results)


def cem_plan(host, core, state, arm, goal, swapped_goal, generator, warm, audit_after_feedback):
    mean = goal.new_zeros((HORIZON, host.action_dim))
    if warm is not None:
        mean[:len(warm)] = warm
    scale = torch.ones_like(mean)
    candidates_log, costs_log = [], []
    before = state_values(state, arm)
    audit = None
    for iteration in range(ITERATIONS):
        noise = torch.randn((SAMPLES, HORIZON, host.action_dim), generator=generator, dtype=goal.dtype)
        candidates = noise.to(goal.device) * scale + mean
        candidates[0] = mean
        predicted = private_predictions(host, core, state, arm, candidates, goal, swapped_goal)
        costs = previous.native_cost(host, predicted, goal)
        if not torch.isfinite(costs).all():
            raise FloatingPointError("Nonfinite native candidate costs")
        if audit_after_feedback and iteration == 0:
            audit = candidate_audit(host, core, state, candidates, goal, swapped_goal, predicted, costs)
        elite = candidates[torch.topk(costs, ELITES, largest=False).indices]
        candidates_log.append(candidates.cpu().numpy())
        costs_log.append(costs.cpu().numpy())
        mean, scale = elite.mean(0), elite.std(0, correction=0)
    assert_readonly(before, state, arm)
    if not torch.isfinite(mean).all():
        raise FloatingPointError("Nonfinite final CEM mean")
    return mean, np.stack(candidates_log), np.stack(costs_log), audit


def read_rgb(env):
    return np.asarray(env.render(), dtype=np.uint8).copy()


@torch.no_grad()
def check(PushT, tasks, host, core):
    """Verify the saved reset panel and one real block without simulator actions."""
    source = json.loads((PREVIOUS / "PREFLIGHT_CPU.json").read_text(encoding="utf-8"))
    restored = []
    for task, expected in zip(tasks, source["records"], strict=True):
        env, image = previous.reset_task(PushT, task)
        try:
            current = env._get_obs()
            state_error = float(np.max(np.abs(current-task["state"][0])))
            rgb_error = float(np.abs(image.astype(np.int16)-task["rgb"][0].astype(np.int16)).mean())
            np.testing.assert_allclose(state_error, expected["initial_state_max_abs_error"], atol=1e-6, rtol=0)
            np.testing.assert_allclose(rgb_error, expected["initial_rgb_mean_abs_difference"], atol=1e-6, rtol=0)
            success = previous.success_record(env, task["state"][25], current)
            if success["success"] != expected["initial_eval"]["success"] or env.window is not None:
                raise AssertionError("The reset or headless contract differs from the fixed panel")
            restored.append(dict(episode=task["episode"], state_error=state_error, rgb_pixel_mae=rgb_error))
        finally:
            env.close()

    task = tasks[0]
    encoded = host.encode_rgb(task["rgb"][[0, 1, -1]])
    initial, observed, goal = encoded[:1], encoded[1:2], encoded[2:]
    swapped_goal = host.encode_rgb(tasks[-1]["rgb"][-1:])
    action = host.pack_actions(torch.as_tensor(task["actions"][:ACTION_BLOCK])[None])
    physical = previous.LatentContext.start(initial, host.history_length).commit(action, observed)
    state = core.start(initial, host.history_length)
    state, gate, receive_delta = core.receive(core.prepare(state, action, goal, host.predict), observed)
    before = state_values(state, "trained_activity")
    plans = action[:, None].repeat(2, HORIZON, 1)
    for arm in ARMS:
        state_for_arm = physical if arm == "native_lewm" else state
        predictions = private_predictions(host, core, state_for_arm, arm, plans, goal, swapped_goal)
        costs = previous.native_cost(host, predictions, goal)
        if predictions.shape != (2, HORIZON, host.latent_dim) or not torch.isfinite(costs).all():
            raise AssertionError(f"Unexpected rollout/cost in preflight for {arm}")
    assert_readonly(before, state, "trained_activity")
    if not torch.isfinite(gate).all() or not torch.isfinite(receive_delta).all():
        raise FloatingPointError("Nonfinite factual receipt in preflight")
    return dict(status="PASSED", interpreter=sys.executable, torch=torch.__version__,
                model_device=str(initial.device), unchanged_reset_panel=restored,
                environment_actions_executed=0, cem_iterations_executed=0,
                verified_arms=ARMS)


@torch.no_grad()
def run_case(PushT, host, core, task, arm, interval, goal, swapped_goal, swapped_episode, output):
    folder = output / f"r{interval:02d}_{arm}_episode{task['episode']:02d}"
    folder.mkdir()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    generator = torch.Generator(device="cpu").manual_seed(0)
    env, image = previous.reset_task(PushT, task)
    goal_state = task["state"][25]
    uses_activity = arm != "native_lewm"
    observed = host.encode_rgb(image[None])
    state = core.start(observed, host.history_length) if uses_activity else previous.LatentContext.start(observed, host.history_length)
    Image.fromarray(task["rgb"][-1]).save(folder / "goal.png")
    Image.fromarray(image).save(folder / "raw_000.png")
    all_states, commands_log, success_log = [env._get_obs().copy()], [], []
    initial = previous.success_record(env, goal_state, all_states[0])
    first_hit = 0 if initial["success"] else None
    warm, replans = None, 0
    tick = time.perf_counter()
    try:
        with (folder / "BLOCKS.jsonl").open("x", encoding="utf-8") as journal:
            while len(commands_log) < BUDGET:
                selected, candidates, costs, audit = cem_plan(
                    host, core, state, arm, goal, swapped_goal, generator, warm,
                    audit_after_feedback=(arm == "trained_activity" and replans == 1),
                )
                search_file = f"search_{replans:02d}.npz"
                np.savez_compressed(folder / search_file, normalized_actions=candidates,
                                    native_costs=costs, selected_mean=selected.cpu().numpy())
                if audit is not None:
                    previous.json_write(folder / "FIXED_CANDIDATE_AUDIT.json", dict(
                        same_root=True, raw_step=len(commands_log), native_score_goal_episode=task["episode"],
                        alternate_conditioning_goal_episode=swapped_episode, candidates=f"{search_file}[0]",
                        **audit,
                    ))
                replans += 1
                execute_blocks = min(interval//ACTION_BLOCK, (BUDGET-len(commands_log))//ACTION_BLOCK)
                for block_in_plan in range(execute_blocks):
                    action = selected[block_in_plan:block_in_plan+1]
                    prepared = core.prepare(state, action, goal, host.predict) if uses_activity else None
                    commands = host.unpack_actions(action)[0].cpu().numpy()
                    for command in commands:
                        _, _, terminated, truncated, _ = env.step(command)
                        arrived_state = env._get_obs().copy()
                        assessment = previous.success_record(env, goal_state, arrived_state)
                        if bool(terminated) != assessment["success"] or truncated:
                            raise AssertionError("Termination disagrees with the native goal predicate")
                        commands_log.append(command.copy())
                        all_states.append(arrived_state)
                        success_log.append(assessment["success"])
                        if assessment["success"] and first_hit is None:
                            first_hit = len(commands_log)
                    image = read_rgb(env)
                    observed = host.encode_rgb(image[None])
                    row = dict(replan=replans, block_in_plan=block_in_plan+1, raw_step=len(commands_log),
                               executed_normalized=action.cpu().tolist(), **assessment)
                    if uses_activity:
                        state, gate, delta = core.receive(prepared, observed)
                        if not torch.isfinite(state.work).all() or not torch.isfinite(state.context.states).all():
                            raise FloatingPointError("Nonfinite public activity state")
                        row.update(gate=gate.squeeze(0).cpu().tolist(), work_rms=float(state.work.square().mean().sqrt()),
                                   factual_delta_rms=float(delta.square().mean().sqrt()))
                    else:
                        state = state.commit(action, observed)
                    Image.fromarray(image).save(folder / f"raw_{len(commands_log):03d}.png")
                    journal.write(json.dumps(row, allow_nan=False)+"\n")
                    journal.flush()
                warm = selected[execute_blocks:].detach()
        if replans != (BUDGET+interval-1)//interval or len(commands_log) != BUDGET:
            raise AssertionError("Actual planning/reception clocks differ from the fixed protocol")
        continuous = first_hit is not None and all(success_log[max(0, first_hit-1):])
        np.savez_compressed(folder / "ACTUAL_TRACE.npz", states=np.asarray(all_states),
                            relative_commands=np.asarray(commands_log), raw_success=np.asarray(success_log))
        result = dict(status="COMPLETED", arm=arm, episode=task["episode"], replan_interval_raw=interval,
                      initial=initial, success=first_hit is not None, first_success_raw_step=first_hit,
                      continuous_post_first_success=continuous, final=assessment, actual_raw_steps=len(commands_log),
                      replans=replans, factual_receptions=len(commands_log)//ACTION_BLOCK, wall_s=time.perf_counter()-tick,
                      alternate_conditioning_goal_episode=swapped_episode if arm == "swapped_goal_at_plan" else None)
        previous.json_write(folder / "RESULT.json", result)
        print(json.dumps(result), flush=True)
        return result
    except BaseException as exc:
        np.savez_compressed(folder / "PARTIAL_TRACE.npz", states=np.asarray(all_states),
                            relative_commands=np.asarray(commands_log), raw_success=np.asarray(success_log))
        previous.json_write(folder / "FAILURE.json", dict(type=type(exc).__name__, message=str(exc),
                            actual_raw_steps=len(commands_log), traceback=traceback.format_exc()))
        raise
    finally:
        env.close()


def summarize(results):
    summary = []
    for interval in INTERVALS:
        for arm in ARMS:
            rows = [r for r in results if r["replan_interval_raw"] == interval and r["arm"] == arm]
            summary.append(dict(arm=arm, interval=interval, first_hit=sum(r["success"] for r in rows),
                                final=sum(r["final"]["success"] for r in rows),
                                continuous=sum(r["continuous_post_first_success"] for r in rows), n=len(rows)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    execution = parser.add_mutually_exclusive_group(required=True)
    execution.add_argument("--check", action="store_true")
    execution.add_argument("--run", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--checkpoint", type=Path, default=HERE.parent / "FINAL.pt")
    parser.add_argument("--output", type=Path, default=HERE / "evaluation")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.75)
    PushT = previous.load_environment_class()
    tasks = previous.tasks_from_file()
    host, core = previous.load_models(args.device, args.checkpoint)
    if args.check:
        record = check(PushT, tasks, host, core)
        previous.json_write(HERE / f"PREFLIGHT_{args.device.upper()}.json", record)
        print(json.dumps(record), flush=True)
        return
    protocol = json.loads((HERE / "PROTOCOL.json").read_text(encoding="utf-8"))
    if not (HERE / "PREFLIGHT_CPU.json").is_file():
        raise FileNotFoundError("Run --check on the fixed panel before evaluation")
    args.output.mkdir(parents=True, exist_ok=False)
    previous.json_write(args.output / "PROTOCOL.json", dict(protocol, checkpoint=str(args.checkpoint),
                                                               device=args.device, interpreter=sys.executable))
    goals = [host.encode_rgb(task["rgb"][-1:]) for task in tasks]
    results = []
    try:
        for interval in INTERVALS:
            for i, task in enumerate(tasks):
                alternate = (i-1) % len(tasks)
                for arm in ARMS:
                    results.append(run_case(PushT, host, core, task, arm, interval, goals[i], goals[alternate],
                                            tasks[alternate]["episode"], args.output))
        previous.json_write(args.output / "RESULT.json", dict(status="COMPLETED", summary=summarize(results), results=results))
    except BaseException as exc:
        previous.json_write(args.output / "FAILURE.json", dict(type=type(exc).__name__, message=str(exc),
                            completed=results, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
```

### 前一层环境与原生评分入口 activity_jepa_convex_pusht_20261205/pusht_mini/run_evaluation.py

```python
"""Fixed author-data PushT mini evaluation; never imports a PushObj environment.

Preparation/check modes execute no environment action or CEM search. Evaluation
requires --run. This is a local eight-task comparison, not the author benchmark.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback
import types

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
SWM = WORK / "benchmark_runtime/H-JEPA/stable_worldmodel"
PYMUNK = WORK / "benchmark_runtime/ant_preflight_venv/Lib/site-packages/pymunk"
sys.path.insert(0, str(WORK))
from activity_jepa import ActivityJEPA
from gile_lewm import make_host
from lewm_context import LatentContext


def source_module(name, path, package=False):
    spec = importlib.util.spec_from_file_location(name, path,
        submodule_search_locations=[str(path.parent)] if package else None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_environment_class():
    """Load unchanged source modules with their actual Pymunk7 dependency.

    Camera's Transformers4.46 matches the pretrained host. Its Pymunk6 does not
    implement this source's on_collision API. Select the existing ABI-compatible
    Pymunk7 explicitly; do not monkeypatch either physics API or environment.
    Package namespaces avoid importing H-JEPA's unrelated training/world stack.
    """
    if "stable_worldmodel" in sys.modules or "pymunk" in sys.modules:
        raise RuntimeError("Run in a fresh process to bind the explicit environment dependencies")
    # Existing supplemental pure-Python dependencies (loguru/win32_setctime)
    # come after camera's own packages, preserving its Transformers4/Torch.
    sys.path.append(str(PYMUNK.parent))
    sys.path.insert(1, str(WORK / "pushobj_import_overlay"))  # existing CPython3.10 Shapely binary only
    source_module("pymunk", PYMUNK / "__init__.py", package=True)
    for name, path in (("stable_worldmodel", SWM), ("stable_worldmodel.envs", SWM / "envs"),
                       ("stable_worldmodel.envs.pusht", SWM / "envs/pusht")):
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    package = sys.modules["stable_worldmodel"]
    package.utils = source_module("stable_worldmodel.utils", SWM / "utils.py")
    package.spaces = source_module("stable_worldmodel.spaces", SWM / "spaces.py")
    source_module("stable_worldmodel.envs.utils", SWM / "envs/utils.py")
    module = source_module("stable_worldmodel.envs.pusht.env", SWM / "envs/pusht/env.py")
    return module.PushT


def load_models(device, checkpoint):
    host = make_host("pusht", device).eval().requires_grad_(False)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    core = ActivityJEPA(saved["dim"], saved["heads"], saved["K"]).to(device)
    core.load_state_dict(saved["activity_state_dict"], strict=True)
    core.eval().requires_grad_(False)
    if host.latent_dim != saved["dim"]:
        raise ValueError("The activity checkpoint and native visual space differ")
    return host, core


def reset_task(PushT, task):
    env = PushT(resolution=224, relative=True, render_mode="rgb_array")
    # Exactly the source environment's recorded-state restoration semantics.
    env.reset(seed=0, options={"variation": []})
    # Original eval.py resets, then invokes these two dataset callables.
    # Passing a contact goal through reset would physically step that goal
    # before the initial state and leave unrecorded block motion behind.
    env._set_state(task["state"][0].copy())
    env._set_goal_state(task["state"][25].copy())
    return env, np.asarray(env.render(), dtype=np.uint8).copy()


def success_record(env, goal, state):
    success, distance = env.eval_state(goal, state)
    difference = abs(float(goal[4] - state[4]))
    wrapped = min(difference, 2*np.pi-difference)
    position = float(np.linalg.norm(goal[:4]-state[:4]))
    independent = position < 20 and wrapped < np.pi/9
    if bool(success) != independent:
        raise AssertionError("The native PushT success predicate and independent calculation disagree")
    return dict(success=bool(success), state_distance=float(distance),
                joint_position_error=position, wrapped_angle_error=wrapped)


def state_values(state, arm):
    context = state.context if arm == "trained_activity" else state
    return tuple(x.clone() for x in (context.states, context.actions,
        state.work if arm == "trained_activity" else None) if x is not None)


def assert_readonly(before, state, arm):
    after = state_values(state, arm)
    if len(before) != len(after) or any(not torch.equal(a, b) for a, b in zip(before, after)):
        raise AssertionError("Private candidate evaluation mutated the committed factual state")


def private_predictions(host, core, state, arm, actions):
    if arm == "trained_activity":
        return core.rollout(state, actions[None], host.predict)[0]
    return state.repeat_interleave(len(actions)).rollout(actions, host.predict)


def native_cost(host, predictions, goal):
    count = len(predictions)
    return host.model.criterion({"predicted_emb": predictions[None],
                                "goal_emb": goal[:, None, None].expand(1, count, 1, -1)})[0]


def cem_plan(host, core, state, arm, goal, horizon, generator, warm):
    """CEM: 128 samples, 15 updates, 13 elites, final elite mean.

    Literal sampling/update equations of released stable-worldmodel CEM:
    normalized Gaussian coordinates, forced current mean, population std.
    Every new solve resets std to one; the previous unexecuted mean is reused.
    """
    mean = goal.new_zeros((horizon, host.action_dim))
    if warm is not None:
        mean[:len(warm)] = warm
    scale = torch.ones_like(mean)
    candidates_log, costs_log = [], []
    before = state_values(state, arm)
    for _ in range(15):
        noise = torch.randn((128, horizon, host.action_dim), generator=generator, dtype=goal.dtype)
        candidates = noise.to(goal.device) * scale + mean
        candidates[0] = mean
        predicted = private_predictions(host, core, state, arm, candidates)
        costs = native_cost(host, predicted, goal)
        if not torch.isfinite(costs).all():
            raise FloatingPointError("Nonfinite native candidate costs")
        elite = candidates[torch.topk(costs, 13, largest=False).indices]
        candidates_log.append(candidates.cpu().numpy())
        costs_log.append(costs.cpu().numpy())
        mean, scale = elite.mean(0), elite.std(0, correction=0)
    assert_readonly(before, state, arm)
    if not torch.isfinite(mean).all():
        raise FloatingPointError("Nonfinite final CEM mean")
    return mean, np.stack(candidates_log), np.stack(costs_log)


def json_write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def tasks_from_file():
    with np.load(HERE / "TASKS.npz", allow_pickle=False) as data:
        return [dict(episode=int(data["episode"][i]), source_start_row=int(data["source_start_row"][i]),
                     rgb=data["rgb"][i].copy(), state=data["state"][i].copy(),
                     actions=data["actions"][i].copy()) for i in range(8)]


@torch.no_grad()
def check(PushT, tasks, host, core):
    import pygame
    import pymunk
    import transformers
    records = []
    for task in tasks:
        env, image = reset_task(PushT, task)
        current = env._get_obs()
        difference = np.abs(image.astype(np.int16)-task["rgb"][0].astype(np.int16))
        record = dict(episode=task["episode"], initial_state_max_abs_error=float(np.max(np.abs(current-task["state"][0]))),
                      initial_rgb_equal=bool(np.array_equal(image, task["rgb"][0])),
                      initial_rgb_mean_abs_difference=float(difference.mean()),
                      initial_rgb_max_abs_difference=int(difference.max()),
                      initial_eval=success_record(env, task["state"][25], current))
        # The author's setter advances physics once. Mid-trajectory states
        # contain nonzero velocity, so record actual drift rather than pretend
        # that the 7-D dataset state restores the complete simulator state.
        if not np.isfinite(current).all():
            raise FloatingPointError("Native reset returned nonfinite state")
        if env.window is not None:
            raise AssertionError("Headless reset opened a display window")
        if task["episode"] == 0:
            Image.fromarray(image).save(HERE / "preflight_rendered_initial.png")
            Image.fromarray(task["rgb"][0]).save(HERE / "preflight_recorded_initial.png")
            Image.fromarray(task["rgb"][-1]).save(HERE / "preflight_recorded_goal.png")
        records.append(record)
        env.close()
    # One recorded block: no action is sent to the simulator.
    task = tasks[0]
    encoded = host.encode_rgb(task["rgb"][[0, 1, -1]])
    initial, arrived, goal = encoded[:1], encoded[1:2], encoded[2:]
    action = host.pack_actions(torch.as_tensor(task["actions"][:5])[None])
    context = LatentContext.start(initial, host.history_length)
    prediction = context.rollout(action[:, None], host.predict)
    activity = core.start(initial, host.history_length)
    prepared = core.prepare(activity, action, goal, host.predict)
    updated = core(prepared, arrived)
    candidate = private_predictions(host, core, updated, "trained_activity", action[:, None])
    if not all(torch.isfinite(x).all() for x in (prediction, updated.context.current, candidate)):
        raise FloatingPointError("Nonfinite recorded-block preflight")
    reference_pixels = torch.as_tensor(task["rgb"][:1], device=initial.device).permute(0,3,1,2).float()/255
    mean = reference_pixels.new_tensor((.485,.456,.406))[None,:,None,None]
    std = reference_pixels.new_tensor((.229,.224,.225))[None,:,None,None]
    reference_pixels = (reference_pixels-mean)/std
    reference = host.model.rollout({"pixels":reference_pixels[None,None]},action[None,:,None],history_size=3)
    torch.testing.assert_close(prediction[0], reference["predicted_emb"][0,0,1:], atol=5e-6, rtol=1e-5)
    return dict(status="PASSED", interpreter=sys.executable, torch=torch.__version__,
                cuda_available=torch.cuda.is_available(), transformers=transformers.__version__,
                pygame=pygame.version.ver, pymunk=pymunk.version, environment_source=str(SWM / "envs/pusht/env.py"),
                model_device=str(initial.device), history_size=host.history_length, latent_dim=host.latent_dim,
                native_reference_max_abs_error=float((prediction[0]-reference["predicted_emb"][0,0,1:]).abs().max()),
                environment_actions_executed=0, cem_iterations_executed=0,
                records=records,
                rendering_note="Author setter advances physics one step; seven-D state omits block velocities and collision cache. Simulator observations use source renderer, and restored state/RGB drift is recorded. This is not an exact replay of the recorded state.")


@torch.no_grad()
def run_case(PushT, host, core, task, arm, replan_interval, output):
    folder = output / f"r{replan_interval:02d}_{arm}_episode{task['episode']:02d}"
    folder.mkdir()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    generator = torch.Generator(device="cpu").manual_seed(0)
    env, image = reset_task(PushT, task)
    goal_state, goal_rgb = task["state"][25], task["rgb"][-1]
    goal = host.encode_rgb(goal_rgb[None])
    observed = host.encode_rgb(image[None])
    state = core.start(observed, host.history_length) if arm == "trained_activity" else LatentContext.start(observed, host.history_length)
    Image.fromarray(goal_rgb).save(folder / "goal.png")
    Image.fromarray(image).save(folder / "raw_000.png")
    all_states, commands_log, success_log = [env._get_obs().copy()], [], []
    initial = success_record(env, goal_state, all_states[0])
    first_hit = 0 if initial["success"] else None
    warm = None
    rows = []
    replans = 0
    tick = time.perf_counter()
    try:
        with (folder / "BLOCKS.jsonl").open("x", encoding="utf-8") as journal:
            while len(commands_log) < 50:
                selected, candidates, costs = cem_plan(host, core, state, arm, goal, 5, generator, warm)
                np.savez_compressed(folder / f"search_{replans:02d}.npz", normalized_actions=candidates,
                                    native_costs=costs, selected_mean=selected.cpu().numpy())
                replans += 1
                execute_blocks = min(replan_interval//5, (50-len(commands_log))//5)
                for block_in_plan in range(execute_blocks):
                    action = selected[block_in_plan:block_in_plan+1]
                    # Even between replans, every actual block prepares and receives once.
                    prepared = core.prepare(state, action, goal, host.predict) if arm == "trained_activity" else None
                    commands = host.unpack_actions(action)[0].cpu().numpy()
                    for command in commands:
                        _, _, terminated, truncated, _ = env.step(command)
                        arrived_state = env._get_obs().copy()
                        assessment = success_record(env, goal_state, arrived_state)
                        if bool(terminated) != assessment["success"] or truncated:
                            raise AssertionError("Native environment termination disagrees with its goal predicate")
                        commands_log.append(command.copy()); all_states.append(arrived_state)
                        success_log.append(assessment["success"])
                        if assessment["success"] and first_hit is None:
                            first_hit = len(commands_log)
                    image = np.asarray(env.render(), dtype=np.uint8).copy()
                    observed = host.encode_rgb(image[None])
                    state = core(prepared, observed) if arm == "trained_activity" else state.commit(action, observed)
                    Image.fromarray(image).save(folder / f"raw_{len(commands_log):03d}.png")
                    row = dict(block=len(rows)+1, replan=replans, block_in_plan=block_in_plan+1,
                               raw_step=len(commands_log), **assessment,
                               ever_success=first_hit is not None, executed_normalized=action.cpu().tolist(),
                               work_rms=float(state.work.square().mean().sqrt()) if arm == "trained_activity" else None)
                    journal.write(json.dumps(row, allow_nan=False)+"\n"); journal.flush(); rows.append(row)
                    np.savez_compressed(folder / "ACTUAL_TRACE.npz", states=np.asarray(all_states),
                                        relative_commands=np.asarray(commands_log), raw_success=np.asarray(success_log))
                warm = selected[execute_blocks:].detach()
        expected_replans = (50+replan_interval-1)//replan_interval
        if replans != expected_replans or len(rows) != 10:
            raise AssertionError("Actual planning/reception clocks differ from the fixed protocol")
        result = dict(status="COMPLETED", arm=arm, episode=task["episode"], replan_interval_raw=replan_interval,
                      model_horizon=5, initial=initial, success=first_hit is not None,
                      first_success_raw_step=first_hit, final=assessment, actual_raw_steps=len(commands_log),
                      replans=replans, factual_receptions=len(rows), wall_s=time.perf_counter()-tick)
        json_write(folder / "RESULT.json", result)
        print(json.dumps(result), flush=True)
        return result
    except BaseException as exc:
        np.savez_compressed(folder / "PARTIAL_TRACE.npz", states=np.asarray(all_states),
                            relative_commands=np.asarray(commands_log), raw_success=np.asarray(success_log))
        json_write(folder / "FAILURE.json", dict(type=type(exc).__name__, message=str(exc),
                   actual_raw_steps=len(commands_log), traceback=traceback.format_exc()))
        raise
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--checkpoint", type=Path, default=HERE.parent / "FINAL.pt")
    parser.add_argument("--output", type=Path, default=HERE / "evaluation")
    args = parser.parse_args()
    if args.run == args.check:
        parser.error("Choose exactly one of --check or --run")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.75)
    PushT = load_environment_class()
    tasks = tasks_from_file()
    host, core = load_models(args.device, args.checkpoint)
    if args.check:
        record = check(PushT, tasks, host, core)
        json_write(HERE / f"PREFLIGHT_{args.device.upper()}.json", record)
        print(json.dumps(record), flush=True)
        return
    protocol = json.loads((HERE / "PROTOCOL.json").read_text(encoding="utf-8"))
    if not (HERE / "PREFLIGHT_CPU.json").is_file():
        raise FileNotFoundError("The source/model/environment CPU preflight is required")
    args.output.mkdir(parents=True, exist_ok=False)
    json_write(args.output / "PROTOCOL.json", dict(protocol, checkpoint=str(args.checkpoint), device=args.device,
                                                   interpreter=sys.executable))
    results = []
    try:
        for interval in protocol["replanning_raw_intervals"]:
            for task in tasks:
                for arm in protocol["arms"]:
                    results.append(run_case(PushT, host, core, task, arm, interval, args.output))
        json_write(args.output / "RESULT.json", dict(status="COMPLETED", results=results))
    except BaseException as exc:
        json_write(args.output / "FAILURE.json", dict(type=type(exc).__name__, message=str(exc),
                   completed=results, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
```
