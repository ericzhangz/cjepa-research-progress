# PRBD 代码与实测记录 · 2026-11-27

**本目录于2026-11-28更新，沿用11月27日发布位置。** 新增完整原生响应接续、真实PushT单轨64次联合更新、同事实输入介入与逐样本结果。此前16步PCA子路径的代码、结果和有限核验仍保留，未以新结果覆盖旧数据。此次发布没有运行新训练或规划。

## 本次更新

[完整事实报告](runs/prbd_current_frame_read_20261124/NATIVE_RESPONSE_REPORT.md) · [实际计算与信息流](NATIVE_RESPONSE_IMPLEMENTATION.md) · [数值汇总](runs/prbd_current_frame_read_20261124/native_response_summary.json) · [执行协议](runs/prbd_current_frame_read_20261124/native_response_protocol.json)

| 内容 | 文件 |
|---|---|
| 原生接收：旧准备、当前事实、完整视觉写入 | [amortized_reception.py](runs/prbd_current_frame_read_20261124/amortized_reception.py) |
| 同一predictor的条件响应、二阶矩和实际评分 | [conditional_response.py](runs/prbd_current_frame_read_20261124/conditional_response.py) |
| 真实单轨序贯学习与固定删除对照 | [response_learning.py](runs/prbd_current_frame_read_20261124/response_learning.py) |
| 64次联合更新完整记录 | [JSONL](runs/prbd_current_frame_read_20261124/native_response_training.jsonl) |
| 初始／最终逐样本测量 | [初始](runs/prbd_current_frame_read_20261124/native_response_initial.json) · [最终](runs/prbd_current_frame_read_20261124/native_response_evaluation.json) |
| 固定旧预测帧，仅改变当前线索接收 | [代码](runs/prbd_current_frame_read_20261124/native_response_consumption_audit.py) · [JSON](runs/prbd_current_frame_read_20261124/native_response_consumption.json) |
| 零写入与终点激活读取核查 | [原生检查](runs/prbd_current_frame_read_20261124/native_response_checks.json) · [trace检查](runs/prbd_current_frame_read_20261124/native_response_trace_checks.json) |

8条拟合轨迹、8条本次接收器训练外但曾用于开发的评估轨迹，均来自宿主公开训练数据。两个目标取自排除回合的记录观察。64次联合更新包含θ、ψ各64步，不是64个总优化器步。

| H4测量 | 数值 |
|---|---:|
| 原冻结宿主原点评分，对真实目标代价的平方风险 | 0.00994220 |
| 训练后同predictor／M7评分，全部零写入 | 0.04090353 |
| 训练后同predictor／M7评分，完整写入 | 0.03735964 |
| 完整写入相对零写入风险降低的回合数 | 3/8 |
| 完整视觉MSE，原冻结宿主／最终完整写入 | 0.09352694 / 0.29090639 |
| 空条件χ两端接续平方差，初始化／最终 | 0.03732364 / 0.00286217 |
| 首次写入帧已出窗时，仅经当前接收的风险收益 | −2.37105e-6（4/8回合为正） |

H1同评分器完整写入风险为0.03004510，零写入为0.05156329，8/8回合均值降低。21项CPU接口测试通过；原生空条件tokens与原调用相等。上述统计不包含官方候选排序、MPC成功率、物理孪生历史、活动反转／解除或LeWM验证。

## 保留的11月27日首次发布

原16步实现入口已明确命名为 [response_learning_archived_pca.py](runs/prbd_current_frame_read_20261124/response_learning_archived_pca.py)。历史审计显式引用该文件。

[原实现记录](IMPLEMENTATION.md) · [原实验数据](RESULTS.md) · [原数值汇总](SUMMARY.json) · [有限核验](FINITE_REFERENCE.md) · [完整文件清单](SOURCE_FILES.json)

## 复算与资产范围

本次加入 `.py`、`.json`、`.jsonl`、`.md`，保留源码原执行逻辑。原始JSON中的本地路径描述执行机器；本包未加入RGB/NPZ、模型权重、训练检查点或大体积预测张量。旧JSON小型参数属于16步PCA实验，不属于本轮64次联合更新。

从本目录执行 `python runs/prbd_current_frame_read_20261124/summarize_native_response.py`，可只用已发布JSON重算本轮摘要；`python recompute_summary.py` 核对旧16步摘要。两者均不加载模型或训练。GPU复演还需报告列明的外部资产及环境；本目录所收录作者宿主源码为相关文件集合，不是完整依赖分发。两份proposal和研究日志不在本次上传范围。
