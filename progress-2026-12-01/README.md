# PRBD 代码与实测记录 · 2026-12-01

本版收录 LeWM 原生视觉接收、真实序贯更新和后果评分的核心源码。记录包括 PushT 局部测试、Visual AntMaze 离线学习与接收干预，以及官方 Ant 任务的本地小规模部署。

| 内容 | 文件 |
|---|---|
| 原生接收、短窗、活动态与预测器的实际信息流 | [实现说明](IMPLEMENTATION.md) |
| 独立轨迹数、对照、运行预算及结果 | [事实报告](RESULTS.md) · [数值汇总](SUMMARY.json) |
| 真实序贯训练和成对接收 | [核心代码](runs/prbd_lewm_tension_20261130/ant_activity/learn_factual.py) · [训练日志](runs/prbd_lewm_tension_20261130/ant_activity/extension_learning/training.jsonl) |
| 冻结权重的两笔接收对照 | [回放入口](runs/prbd_lewm_tension_20261130/ant_activity/paired_receipt_replay.py) · [64 项结果](runs/prbd_lewm_tension_20261130/ant_activity/paired_receipt_replay.json) · [报告](runs/prbd_lewm_tension_20261130/ant_activity/PAIRED_RECEIPT_REPORT.md) |
| 早读／晚读分别拟合 | [24 次更新](runs/prbd_lewm_tension_20261130/ant_activity/original_goal_data/matched_reception_learning/training.jsonl) · [开发与持出报告](runs/prbd_lewm_tension_20261130/ant_activity/MATCHED_RECEPTION_RESULTS.md) |
| 同起点的真实候选后果与原生评分 | [60 个读点报告](runs/prbd_lewm_tension_20261130/ant_activity/original_goal_data/CANDIDATE_RECEIPT_COMPARISON.md) · [回放和评分入口](runs/prbd_lewm_tension_20261130/ant_activity/original_goal_data/paired_first_arrival_replay.py) |
| 同帧交换旧准备 | [协议](runs/prbd_lewm_tension_20261130/ant_activity/arrival_interaction_protocol.json) · [逐笔结果](runs/prbd_lewm_tension_20261130/ant_activity/arrival_interaction_rows.jsonl) |
| 官方 Ant 小规模部署 | [原生 last2 记录](runs/prbd_lewm_tension_20261130/ant_activity/receiver_deployment/result.json) · [修正后首达评分的部分记录](runs/prbd_lewm_tension_20261130/ant_activity/original_goal_data/first_arrival_deployment/partial_verification.json) |
| 12 月 1 日研究记录 | [当天日志](research/PRBD_RESEARCH_LOG_20261201.md) |
| 文件清单与归档复算 | [逐文件清单](SOURCE_FILES.json) · [复算程序](recompute_summary.py) |

在本目录运行 `python recompute_summary.py` 可由归档 JSON 和 JSONL 重建 `SUMMARY.json`。本版包含关键 Python、JSON、JSONL 与 Markdown。模型权重、视频、HDF5、运行环境及外部仓库属于复演所需的独立资产。逐笔记录中的本地路径反映原运行环境。发布核验使用已有记录和 CPU 软件回归。
