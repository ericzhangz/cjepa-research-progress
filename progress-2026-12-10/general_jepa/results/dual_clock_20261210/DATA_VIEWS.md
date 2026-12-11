# 12.10 双时钟学习数据视图

两个小数据包由 [导出与原始档案逐项校验入口](../../build_dual_clock_training_views.py) 从本机先前冻结的真实实验档案构建。它们存储编码后潜态与动作，不包含原始图像、环境、发布版模型权重，也不能用于重新执行真实物理互动。

[Ant 原目标固定菜单](ANT_FIXED_MENU_DATA.pt) 大小 9,564,723 字节。包含 8 个拟合与 4 个开发菜单的 11 笔已编码前缀事实、10 个已执行动作块、8 条到原 raw350 的 60 块封存控制带、原始 256 维视觉目标、各候选实际首达标签、已记录候选物理后继及布尔 mask。原始保存的不可得后继位置仍由 mask 标记，不能当成事实。发布版目标档案缺少本体目标编码，训练模型将视觉目标后 128 维设为零占位。导出时逐项调用原生 `_validate` 并重新从 HDF5 核对首达标签与已首达状态。

[FourRoom raw110 训练视图](FOURROOM_RAW110_DATA.pt) 大小 418,749 字节。它从原第 1 轮行为模型完整活动中逐条提取拟合来源 7、11 各 4 条的原始 22 块真实前缀、真实目标、raw110 完整候选、行为混合概率、实际选择、真实候选 probe、原始完整活动首达结果与采样来源。活动之后的真实轨迹未包含在此数据视图，真实终局标签仍是原完整轨迹的结算。该视图未产生新的采样，不能视为完整轨迹，不能用于计算全轨迹新旧策略概率比。

两份包均可由 PyTorch 的 `torch.load(..., weights_only=True)` 读取。若拥有相同发布版 LeWM 模型权重和运行环境，可以从仓库根目录运行训练：

```powershell
python -m general_jepa.train_dual_clock_ant --arm dual_task --steps 4 --device cuda --packet general_jepa/results/dual_clock_20261210/ANT_FIXED_MENU_DATA.pt
python -m general_jepa.train_dual_clock_fourroom_offline --arm dual_task --steps 4 --device cuda --packet general_jepa/results/dual_clock_20261210/FOURROOM_RAW110_DATA.pt
```

`--arm dual_physical` 和 `--arm event_task` 使用同一个对应数据包。FourRoom 的一步重要性比只估计旧行为分布下一次决策改用新策略、后续由旧策略继续的离线风险，不能视为整个活动均由新策略执行的结果。两个训练入口默认将结果写入本目录，重跑同名臂会覆盖同名本地产物。

导出后在同一 CPU 模型权重和输入下，对 Ant 与 FourRoom 各一个固定真实菜单分别用原档案和本视图完整前向重放。两域的所有候选分数和对应总损失逐值一致。该检查支持训练入口读取视图的数值一致性，不替代其余菜单或真实闭环验证。
