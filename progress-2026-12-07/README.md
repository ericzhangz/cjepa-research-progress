# cJEPA · 12 月 6–7 日研究进展

本版记录目标牵引的持续张力计算、两笔真实反馈的接收以及其在后续规划中的实际作用。完成长程任务是研究目的，持续内部计算是候选途径，协调行为以真实闭环证据判断。 [完整方法规格](research/methodology/CJEPA_TENSION_FLOW_SPEC.md) · [张量流与证据链](TENSOR_FLOW_AND_EVIDENCE.md)

| 入口 | 内容 |
|---|---|
| [本轮报告](general_jepa/results/tension_standard_20261207/REPORT.md) · [机器可读总表](general_jepa/results/tension_standard_20261207/RESULTS.json) | PushT 768/768 条完整闭环，FourRoom 本地小测 28/28 条。FourRoom 全量在第 6/350 条暂停，两类结果分别保留。 |
| [共享计算](general_jepa/tension_flow.py) · [训练](general_jepa/stage2_train.py) · [数据构建](general_jepa/stage2_data.py) · [评估和干预](general_jepa/stage3_eval.py) | 准备、真实接收、继续预测，以及后续闭环同权重置零与错配。 |
| [PushT 训练日志](general_jepa/results/tension_standard_20261207/pusht/TRAIN.jsonl) · [FourRoom 训练日志](general_jepa/results/tension_standard_20261207/fourroom/TRAIN.jsonl) · [逐回合结果压缩包](general_jepa/results/tension_standard_20261207/CASE_TRACES.zip) | 两套 256 步训练记录、802 条闭环 JSON/NPZ 配对及可下载的两份工作态模型参数。NPZ 保存仿真状态、动作、成功标记和工作态。 |
| [12 月 6–7 日探索](EXPLORATION_12-06_TO_12-07.md) | 低秩几何、观察锚定、递归施加、无训练路径基线、两类 Stage 0 筛选与 FourRoom 接替导航验证。 |
| [12 月 3–5 日方向收束](HISTORY_12-03_TO_12-05.md) | 精选四个节点，记录从不同输入接口的探索，到以长程活动为目标、持续工作为途径的功能主旨。 |
| [复算与外部资产](REPRODUCE.md) · [文件清单](SOURCE_FILES.json) | 可从归档独立复算首达、末态与在靶驻留。冻结上游模型和原始数据继续由原始发布渠道提供。 |

工作态替换确实改变了候选代价及随后动作。PushT 中完整态相对同权重错配的任务结果没有一致优势。FourRoom 小测的七臂均为 0/4 首达，能够验证接线和动作影响，成功率在本面板内没有区分度。 [PushT 配对统计](general_jepa/results/tension_standard_20261207/pusht/closed_loop/SUMMARY.json) · [FourRoom 小测边界](general_jepa/results/tension_standard_20261207/fourroom_local_smoke/REPORT.md)
