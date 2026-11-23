# 11 月 23 日：发布范围和复算

本目录沿用 11 月 20 日快照。阅读入口：[单文件结果与分析](PRBD_JANUS_RESULTS_20261123.md)。项目算法见 [原生签发、旧写回与滚窗](p1a/prbd_dino_arrival_native_probe.py)、[新实到正规方程](../runs/prbd_janus_finite_write_20261123/native_write.py)、[两笔实到的反向传播](../runs/prbd_janus_joint_step_20261123/implicit.py)。仅实际到达可以改公共工作态。训练目标、时间顺序及式子在上述结果报告中给出。

**可以直接复算的材料。** 仓库内有三组新面板的逐根/逐回合 JSON、8 根与 32 根的实采 RGB/本体/动作或分派、首条训练编码（约 3.4 MB）和小型适配权重、训练信用、工作态、初始协议与复算程序。首训练缓存只含实际轨迹。未来模拟器真值只供评估。无须下载模型即可从数表重算统计汇总，例如在本快照目录执行：

    python runs/prbd_janus_randomized_actions_20261123/verify_estimator.py
    python runs/prbd_janus_randomized_actions_20261123/compare_steps.py
    python runs/prbd_janus_joint_step_20261123/score.py

同路径的 rows.json / joint_rows.json 和 summary.json / joint_summary.json 分开保存初始两臂与追加臂。以上第二条命令重算 joint−reader / joint−frozen 的分根配对区间。复算脚本可能重写同名**输出**，建议在快照副本运行。

**从真实输入重跑原生预测的外部资产。** 完整预训练 predictor、全部官方训练/验证视频、大型 native_tensors.pt 与 DINOv2 权重不在本次提交中。按 [作者 DINO-WM 仓库](https://github.com/gaoyuezhou/dino_wm) 的 Checkpoints / Datasets 安装模型及 pusht_noise 数据；使用真实发布的 PushT checkpoint（模型对象格式）及 [DINOv2 ViT-S/14](https://github.com/facebookresearch/dinov2)。数值环境是 Python 3.10、PyTorch 2.1.1+cu121、torchvision 0.16.1、NumPy、OpenCV 、einops 和 PyYAML；新生成物理需要作者 PushTEnv 的依赖。设置环境变量 PRBD_DINO_CHECKPOINT 指向 model_latest.pth；PRBD_ASSETS 指向内含 extracted_datasets/pusht_noise/{train,val} 的根。普通日志与新随机面板的编码脚本用 Torch Hub 缓存内 facebookresearch_dinov2_main 源码与 checkpoints/dinov2_vits14_pretrain.pth。只对可信作者原始 checkpoint 使用对象加载。

代码假定作者源码位于 runs/prbd_dino_arrival_native_probe/author_source（可把上游源码置于此处；或从本快照用 python -m research.p1a.prbd_dino_arrival_native_probe sources 获取所用文件）。八根的 factual_panel.npz 已提供；执行下列 measure 从它生成约 374 MB 的 native_tensors.pt，不需再采集或创建此文件。首次 measure 会改写该副本中的 results.json，report 再从生成的张量做算术核对。使用 CUDA 和相同环境：

    python -m research.p1a.prbd_dino_arrival_native_probe measure
    # 旧八根的 report 为可选的归档核对，另外需要原发布包目录结构，见下文。
    python runs/prbd_janus_finite_write_20261123/replay.py
    python runs/prbd_janus_finite_write_20261123/local_direction.py
    python runs/prbd_janus_hold_projection_20261123/replay.py --device cpu
    python runs/prbd_janus_single_track_20261123/run.py
    python runs/prbd_janus_joint_step_20261123/joint.py
    python runs/prbd_janus_implicit_credit_20261123/check.py
    python runs/prbd_janus_implicit_credit_20261123/two_writes.py
    python runs/prbd_janus_randomized_actions_20261123/run.py
    python runs/prbd_janus_randomized_actions_20261123/run.py --joint --reader runs/prbd_janus_joint_step_20261123/reader_step.pt

同样，随机面板随附 factual.npz，故重评分无需重新模拟。上轮八根的输出射线上界与单根切线见 [旧写入射线](../runs/prbd_signed_transfer_audit_20261123/REPORT.md)、[原生切线](../runs/prbd_native_tangent_witness_20261123/REPORT.md)。各协议的固定资料、调用顺序、单位和已知数值误差详见相应 REPORT、PROTOCOL 和逐根记录。本次没有复制用户私人附件、重发上游论文或发布闭环成绩。

旧八根 report 的额外依赖：按 outputs/pusht/checkpoints/model_latest.pth 的发布布局解压，保留 outputs/pusht/hydra.yaml，并将上游原始 outputs.zip 放在 checkpoint.parents[4] 指向的目录。旧 report 并非新面板统计或前向必需步骤；没有这些额外文件时可以直接使用仓库已给的逐根结果。
