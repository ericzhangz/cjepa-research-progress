# 复算和外部资产

在本目录运行以下命令，可从归档重新聚合 AntMaze 的成功首选、配对胜负、PushT 与 FourRoom 的候选覆盖，并核对活动梯度和蒸馏结果。该命令使用 Python 标准库。

~~~text
python verify_results.py
~~~

以下契约测试使用 PyTorch、NumPy、einops 和 pytest。LeWM 小型测试使用本版附带的公开模块源码及其 MIT 许可。

~~~text
python -m pytest -q general_jepa/tests/test_activity_completion.py general_jepa/tests/test_stateful_jepa.py general_jepa/tests/test_joint_predictive.py general_jepa/tests/test_joint_activity_training.py
~~~

| 执行入口 | 输入和适用范围 |
| --- | --- |
| [AntMaze 真实后继](general_jepa/ant_joint_truth.py) | 需要原研究环境、冻结 AntMaze LeWM 模型及归一化、OGBench、源 HDF5 和控制带。归档附带本次实际得到的 \(32\times8\times60\times384\) 后继融合编码及候选真实标签。 |
| [AntMaze 回放](general_jepa/audit_joint_ant.py) | 需要上述宿主和原始公开前缀文件，真实后继可复用本版的 `TRUE_PATHS.pt`。`--checkpoint` 加载首轮联合训练的适配权重，执行独立开发集的训后对照。冷启动和训后记录各自有 JSON 与原始张量。 |
| [活动信用核验](general_jepa/audit_joint_training.py) · [统一训练入口](general_jepa/train_stateful_jepa.py) | 使用独立拟合菜单和本地的 `NATIVE_REVISION_ANT_DATA.pt`。零更新核验和 383 步正式训练分别归档，后者使用 `--joint --complete-fit-pass`。 [冻结协议](general_jepa/results/ant_joint_predictive_20261209/fit_full_pass/PROTOCOL.json) |
| [PushT 蒸馏](general_jepa/distill_stateful_pusht.py) | 需要原三帧 LeWM 及 128/32 源的本地轨迹包。公开本次日志和本项目 LoRA／角色参数。 |
| [PushT 续行采集](general_jepa/collect_pusht_activity_branches.py) · [FourRoom 续行采集](general_jepa/collect_stateful_fourroom.py) | 本版提供候选结局、数值审计、切分和原始协议。原始 RGB 渲染分片、上游模型权重、源数据包和虚拟环境由原运行环境提供，因此当前导出可复核结果，完整重跑仍需配齐外部输入。 |

本版的上游 LeWM 和 H-JEPA 代码摘录保留对应 MIT 许可证。实现归档依赖已有上游运行树。 [LeWM 许可](research_sources_2026-11-03/lewm_representation/code/LICENSE) · [H-JEPA 许可](runs/prbd_lewm_tension_20261130/benchmark_runtime/H-JEPA/LICENSE)
