# 通用接口与 PushT 无训练基线诊断

本报告记录按本轮指令完成的接口拆分、无标签离线采样、冻结宿主诊断及其限制；不包含新模型训练。原研究提案没有修改。数值结果以本文件所链接的机器可读记录为准。

## 1. 数据集与环境盘点

下表列出已核查的主要原始离线资产与完整性；完整路径清单另见 资产候选索引（原工作区资料）。索引按照文件扩展名自动列举，也包含权重和实验产物，不能将其全部视为独立训练数据集。

| 资产 | 位置 | 规模 / 可用性 |
|---|---|---|
| H-JEPA PushT 验证集 | pusht_expert_val.h5（原工作区资料） | 完整，21 条源轨迹；本轮下载，约 16.2 MB |
| LeRobot PushT | `D:/cjepa/research_sources_2026-10-22/lewm_assets/lerobot_pusht/` | 206 轨迹、25,650 帧；视频与 Parquet；与宿主预训练的重叠未知 |
| PhysiCalWorld PushT 训练分片 | `D:/cjepa/runs/prbd_current_frame_read_20261124/official_pusht_train_shard_00.tar` | 完整，505 回合、78,613 帧 |
| PhysiCalWorld PushT 验证分片 | `D:/cjepa/runs/prbd_current_frame_read_20261124/public_assets/official_validation_data/` | shard 27 截断，118 个回合 RGB payload 完整；shard 27–29 数值缓存可用 |
| PushT 紧凑潜表征 | PUSHT_COMPACT.pt（原工作区资料） | 24 条已有轨迹、1,004 个动作块；潜表征及动作，非完整原始视频 |
| PAARBench PushObj | `D:/cjepa/data/pushobj_paarbench_dev_20261203/pushobj_multishape/` | 数值元数据 7,200 train / 800 val；视频仅 16 train / 8 val |
| PushObj 补充视频 | `D:/cjepa/data/pushobj_scorer_calibration64_20261203/pushobj_multishape/` | 64 条额外训练视频 |
| 官方 TwoRoom | `D:/cjepa/runs/prbd_official_protocols_20261119/tworoom/tworoom.tar.zst` | 压缩数据完整，约 3.43 GB；10,000 回合；逻辑 HDF5 未完整解压 |
| H-JEPA FourRoom | `D:/cjepa/runs/prbd_fourroom_preflight_20261202/assets/fourroom_tp35_cross2_goal75_n50_d1.pt` | 50 个固定任务包完整；原模型和 normalizer 在同目录 |
| H-JEPA AntMaze | `D:/cjepa/runs/prbd_lewm_tension_20261130/benchmark_runtime/H-JEPA/h_jepa/assets/eval_trajs/ant/expert_grid_d3_n50.pt` | 50 个固定任务、权重和 normalizer；未见大型训练 HDF5 |
| DINO-WM PointMaze 子集 | `D:/cjepa/runs/prbd_history_interaction_support_20261123/native_pointmaze/dataset_subset/` | 2,000×100 数值状态/动作；只存一条 RGB 轨迹 |
| OGBench Scene 开发记录 | `D:/cjepa/runs/jepa_step1_ogbench_20261129/public/` | 9 条本地开发记录，包含重放；不含官方 play 数据全集 |

活动 `stable_worldmodel` 实现位于 `D:/cjepa/runs/prbd_lewm_tension_20261130/benchmark_runtime/H-JEPA/stable_worldmodel/`。PushT、FourRoomDistractors、OGBAntMaze 有可用源码及已核查的相关权重/任务；OGBCube 有源码与机器人资源，但本地缺对应权重和固定任务；PointMaze、HumanoidMaze 有 wrapper 但当前包未注册相应 ID。TwoRoom 源码和权重保存在独立目录。上述清单描述本地资源，不等同各环境均已在本轮运行。

## 2. 三层接口及采样

这些是可调用接口，不把未指定的动力学伪装成完整实现：

| 文件 / 接口 | 实际语义 |
|---|---|
| [objective.py](general_jepa/objective.py) `commit_observation(prior, observed)` | 提交真实编码 `observed`，独立输出 `observed-prior`；无目标输入 |
| [internal_state.py](general_jepa/internal_state.py) `InternalState.step_internal_state(u_t, context_t, g, obs_available)` | context 可携带内部预测、已执行动作及可选真实接收；具体逐步 transition 由调用者提供，缺失时明确报错；另保留观察到达时的旧 EMA 基线 |
| [scoring.py](general_jepa/scoring.py) `LowRankPotential` / `CheckedPotential` | 前者沿用现有低秩势能；后者调用外部提供的完整势能，检查已求值点非负以及对应 `V(g,g,u)=0`，不自行构造非对称公式 |
| [planning.py](general_jepa/planning.py) `prepare_cem(mean, scale, work, initializer)` | 传递只读语义的工作态副本与 CEM 初始分布给可选调用者实现；不虚构意图先验 |
| [data.py](general_jepa/data.py) `OfflineEpisodeDataset` | 从观测与动作构造真实前向目标对、跨轨迹对、逆序对；不读取 reward、成功标记和物理坐标。跨轨迹、逆序与预测扰动只标记为**无标签对照**，不声称必然不可达 |
| [lewm_rollout.py](general_jepa/lewm_rollout.py) `FrozenLeWMRollout` | 连接冻结 LeWM 和原生 `LatentContext`，对用户提供的扰动动作作私有展开；不调用环境或制造真假标签 |

当前冻结 LeWM 的动作块为 5 个原始动作。接口允许调用者传入每 raw 步的内部预测，但既有宿主没有提供单 raw 步预测及这一持续状态演化公式；本轮没有实现或声称已验证它。外部非对称势能及工作态到 CEM 先验的具体映射同样未由用户规定，本轮未臆造。潜在势能的样本检查不等于全域数学证明。

新接口提供了可替换的代码边界，**尚未接入原研究模型的在线执行主路径**；本轮三臂只运行冻结的原生 LeWM 基线。客观观察与残差的公开读取使用张量复制隔离调用方；Python 张量本身并非绝对不可变。

原生 LeWM 适配器 smoke 使用一个真实离线 latent 起点和 4 个动作块，输出 `[1,4,192]`，首步与直接调用原生 predictor 的差为 0；此接口从单帧起步，不声称已经接入三帧真实历史。无环境动作、无参数更新。smoke 代码（原工作区资料） · 机器记录（原工作区资料）

## 3. 样本、预算与成功判定

H-JEPA 发布的 [PushT 验证文件](https://huggingface.co/datasets/jepa-world-models/h-jepa/resolve/main/pusht_expert_val.h5) 与其所述 LeWM 训练文件分开。本轮在不查看结果的规则下，从 21 条源轨迹各取 raw0→raw25，另从前 11 条取 raw25→raw50，得到 32 个不同起点与目标的评估回合。[选择与限制](general_jepa/assets/pusht_val_32_manifest.json) · 实际面板（原工作区资料）

**统计单位限制：32 个回合来自 21 条源轨迹，11 对共享源轨迹，不能写成 32 条相互独立的源轨迹。** 与旧开发面板使用不同数据资产；32 个起点和旧 8 个已记录起点无完全相同的 7 维状态。不同资产不证明潜在近重复完全不存在。manifest 中的 `independent_of_host_pretraining` 是依据公开 train / val 文件来源的声明，载入器只检查该声明及文字说明，并未对预训练全部样本做逐项核验。本轮因此满足 32 个新评估回合和发布数据划分层面的隔离，**没有证明 32 条独立源轨迹或逐样本严格无重合**。

使用现有 PushT 源环境的 `_set_state` 恢复 7 维记录；该 setter 会推进一次物理步，记录也不包含完整物体速度及接触缓存，因此不声称精确重放源轨迹。每个结果记录实际恢复状态与源记录的最大差。

冻结原生 LeWM；每个回合 50 raw 步，每 5 步接收真实图像，规划跨度 5 个动作块；重规划间隔分别为 5、15、25 raw 步。CEM 每次 128 候选、15 轮、13 精英，同一回合/方法使用 seed 0；执行最终精英均值。实际模型输入为真实 RGB、目标图和合法动作。只有评估器读取环境状态作原生成功判定；不用于训练、候选监督或模型输入。

原生终点臂沿用既有规划器的剩余均值 warm start；纯路径臂每次冷启动；warmstart 路径臂继承上一轮未执行均值。因此**比较终点评分与路径评分时，应以 warmstart 路径臂作为同初始化对照**；两条路径臂之差用于观察 warm start。`h=25` 已执行完整 25 步计划，通常没有剩余均值可继承。每个方法回合成功后继续控制至 raw50，首达、末态与驻留分开统计，不声称是官方成功后冻结协议。

* 首达：raw0–50 曾满足环境成功；末态：raw50 成功。
* 驻留比例：对曾首达的回合，从首次成功所在步到 raw50 的成功步比例；表中为这些回合的宏平均，未首达记未定义。
* A 表示**从未首达**；B 表示**曾首达但 raw50 不成功**。这两个轨迹结果可自动计算，但不能仅凭它们证明“错误一侧卡死”“非凸局部极小”“推手导致过冲”。A/B 占比同时标明分母。

每个回合保存原始状态、实际动作和逐步成功序列；不重置后为候选生成真实分支标签。训练侧采样器不会读取这些评估真值。

## 4. 基线结果

三臂均完成全部 32 个任务，合计 **288 个评估回合、14,400 个实际环境步**。每格均以 32 个回合为分母；驻留是曾首达回合的宏平均。

| 重规划 | 基线 | 首达 | raw50 末态 | 首达后驻留比例 |
|---:|---|---:|---:|---:|
| 5 | 原生终点 + warm start | 9/32（28.13%） | 0/32（0%） | 19.31%（9 回合） |
| 5 | 欧氏路径，冷启动 | 25/32（78.13%） | 19/32（59.38%） | 82.85%（25 回合） |
| 5 | 欧氏路径 + warm start | 25/32（78.13%） | 17/32（53.13%） | 60.25%（25 回合） |
| 15 | 原生终点 + warm start | 12/32（37.50%） | 1/32（3.13%） | 19.75%（12 回合） |
| 15 | 欧氏路径，冷启动 | 23/32（71.88%） | 17/32（53.13%） | 70.27%（23 回合） |
| 15 | 欧氏路径 + warm start | 23/32（71.88%） | 16/32（50.00%） | 68.56%（23 回合） |
| 25 | 原生终点 + warm start | 19/32（59.38%） | 15/32（46.88%） | 47.57%（19 回合） |
| 25 | 欧氏路径，冷启动 | 20/32（62.50%） | 14/32（43.75%） | 58.34%（20 回合） |
| 25 | 欧氏路径 + warm start | 20/32（62.50%） | 14/32（43.75%） | 58.34%（20 回合） |

以下 A/B 比例的分母是 **raw50 未成功的回合数**，而不是全部 32 个回合：

| 重规划 | 基线 | A：从未首达 / 末态失败 | B：首达后末态失败 / 末态失败 |
|---:|---|---:|---:|
| 5 | 原生终点 + warm start | 23/32（71.88%） | 9/32（28.13%） |
| 5 | 欧氏路径，冷启动 | 7/13（53.85%） | 6/13（46.15%） |
| 5 | 欧氏路径 + warm start | 7/15（46.67%） | 8/15（53.33%） |
| 15 | 原生终点 + warm start | 20/31（64.52%） | 11/31（35.48%） |
| 15 | 欧氏路径，冷启动 | 9/15（60.00%） | 6/15（40.00%） |
| 15 | 欧氏路径 + warm start | 9/16（56.25%） | 7/16（43.75%） |
| 25 | 原生终点 + warm start | 13/17（76.47%） | 4/17（23.53%） |
| 25 | 欧氏路径，冷启动 | 12/18（66.67%） | 6/18（33.33%） |
| 25 | 欧氏路径 + warm start | 12/18（66.67%） | 6/18（33.33%） |

`h=25` 两个路径臂结果一致，规划执行完 5 个动作块后没有剩余动作均值可继承。A/B 仅按成功轨迹分类；这些数字没有自动识别物块哪一侧、接触原因或局部极小值。

独立复核所有 288 个实际轨迹的逐步成功、首达、末态、驻留，以及 96 组同任务三臂初态，发现 **0 处不一致**。实际恢复起点记录的最大分量偏差可在逐回合结果中查看。总运行时间约 **655 秒**，不含数据准备；GPU 内存上限设为可用显存的 75%，未记录进程显存峰值。

逐回合 JSONL（原工作区资料） · [汇总](general_jepa/results/holdout32/SUMMARY.json) · 全量记录复核（原工作区资料） · 复核脚本（原工作区资料） · [逐回合实际轨迹](general_jepa/results/holdout32/)

## 5. 离线潜空间时间顺序诊断

对验证集每条源轨迹固定 raw0 到 raw25，将 raw25 的冻结 LeWM 编码作为目标。对每个 `0≤i<j<25` 比较平方欧氏距离：若更早的 `i` 反而比 `j` 更接近目标，则计一条时间顺序违例。21 条轨迹共 6,300 对，平局 0，对应 **160/6,300 = 2.5397%**。这只是示范轨迹内的时间差与编码欧氏距离关系；它不证明物理距离、不可达性或绕障，也不能作为独立样本数 6,300 的任务成功率。

诊断代码（原工作区资料） · 逐轨迹距离与统计（原工作区资料） · 冻结编码输入（原工作区资料）

## 6. 代码、检查与执行边界

* 接口代码、离线采样与无训练基线：[general_jepa/](general_jepa/)。
* 接口、采样、诊断及旧锚定 / 递归回归共 **49 项通过**，1 条 PyTorch `TypedStorage` 弃用警告：[接口测试](general_jepa/tests/test_interfaces.py)、数据测试（原工作区资料）、诊断指标测试（原工作区资料）、冻结宿主适配测试（原工作区资料）。
* 现有锚定 / 递归实现和其测试仍保留；无参数拟合、无新损失和无模拟器多分支训练标签。
* 本轮按用户目标保留 8 GB 显存、16 GB 内存限制；运行环境为 `C:/Users/ASUS/anaconda3/envs/camera/python.exe`，RTX 4060 Laptop GPU；PyTorch 2.1.1+cu121，冻结模型。
* 参考日志：baseline_run.log（原工作区资料）；执行脚本 [diagnostic_baseline.py](general_jepa/diagnostic_baseline.py)。
