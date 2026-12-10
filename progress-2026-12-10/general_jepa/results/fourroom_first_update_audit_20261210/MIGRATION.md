# FourRoom 检查点与恢复

保留 [`train_fourroom_full_activity.py`](../../train_fourroom_full_activity.py)、真实采样、`stateful_jepa.py` 和 [`full_activity_adjoint.py`](../../full_activity_adjoint.py) 及其仓库依赖。训练使用 NVIDIA CUDA 与支持二阶自动微分的 PyTorch math SDPA。冻结的 H-JEPA 运行时、FourRoom 发布权重、动作归一化和官方任务包在原相对位置加载。接受任务包在另一工作区根下的路径，仍核对其相对位置及其余冻结协议字段。

源实验的 `PROTOCOL.json`、`REAL_PATH_ADJOINT.json`、`setups/` 和各轮完整 `episodes/` 应与检查点一起保留。原第 1、2 轮的 `checkpoint.pt` 都包含被训练参数、AdamW 矩与参数组配置。第 3 轮的活动留在独立目录，原始训练流程只在完整反传和更新提交后写入检查点。恢复入口由最后一个提交的检查点加载模型与优化器，对已保存的活动继续按原有身份和随机种子重放。

后续正式训练从仓库根目录运行原入口。将训练输出目录复制到服务器的可写位置，保留本地原始归档。

```text
python -m general_jepa.train_fourroom_full_activity --device cuda --output <copied-run-directory>
```

当前局部诊断的初始态和匹配对照各保留独立检查点。初始参数由原始 LeWM 权重和记录的初始化种子重建，并通过重新应用首轮 AdamW 后与归档检查点比对。原始活动训练后的实际参数以源实验已提交的检查点为准。

跨系统恢复应先复用现有运行时对应版本，核对已存策略分数、采样概率及事实提交。模拟器快照依赖原 FourRoom 类和 `cloudpickle`，仅在可信运行环境加载。分段伴随会验证已存活动与当前参数的数值一致性。出现不一致时保留原目录和记录，从此前已提交的边界在独立输出路径复现，不把变更后的事实混入旧批次。
