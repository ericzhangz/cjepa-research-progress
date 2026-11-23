"""Render the fixed report from published numeric results."""
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def main():
    ss=json.loads((HERE/'summary.json').read_text());base=ss['arms']
    jpath=HERE/'joint_summary.json';names={'frozen':'冻结宿主','reader':'一次离线 reader 步','joint':'追加：一次联合导数步'}
    if jpath.exists():base.update(json.loads(jpath.read_text())['arms'])
    lines=['# 官方 PushT 物理下，随机执行一个后续动作的独立评价','',
    '每个新根使用相同的实际前缀；独立公平硬币预分配接下来四个块执行北推还是停留。不复位去执行另一条轨迹。32 根中北推 17、停留 15，32/32 根在东推实到时发生接触，全部保留。源动作和接触初态分布沿用既有八根面板；新评估与可读两种物理未来的八根的区别是独立物理场景及只见一个后果。','',
    '各模型固定自己的权重、实到刷新窗口、H1–H4 北推/停留候选，唯一改变是是否把本次已执行东推的后果写进第六块的工作态。法方程、输入和输出坐标与有限写入实验一致。模型不知道硬币结果；生成两条预测不需要生成另一条物理轨迹。reader 权重来自四条官方训练日志的一次固定离线梯度步；只改第六块 FF 入口 LayerNorm 的 404 个增益，未重训整个 FF。联合步若列出，属于在任何联合臂评分前另外登记的归因比较。','',
    '如果 Y 是唯一执行的后果，C 是**冻结宿主省略写入**给出的两个动作预测的中点，Z=2·sign(B)·(Y−C) 在随机分派下是两动作条件均值差的无偏观测。将同根写入与省略的两项平方误差相减，Z 的平方抵消；正值代表写入有益。下表单位是每个公开编码分量的平方，不能与旧八根的 SSE 数值或 TwoRoom 的投影风险直接相减。95% 区间按场景配对重采样，不校正多个跨度；逐根观测量并非个体反事实真值。','',
    '| 权重 | 跨度 | 动作差风险降低 [95% 区间] | 所执行端点 MSE，省略 → 写入 |','|---|---|---:|---:|']
    for k,s in base.items():
        r=s['all']
        for i,(v,lo,hi,a,b) in enumerate(zip(r['gain']['mean'],*r['gain']['paired_CI95'],r['omit']['mean'],r['write']['mean'])):
            lines.append(f'| {names[k]} | H{i+1} | {v:+.5f} [{lo:+.5f}, {hi:+.5f}] | {a:.5f} → {b:.5f} |')
    lines+=['','冻结与一次 reader 步在这个新面板的四个跨度均使动作差风险和实际动作端点误差上升。因公平分派保证行动覆盖，这里的负结果不能用“根本没有另一种动作的监督机会”解释；它也不能单独区分共同预测漏入工作态、移动方向表达不对或接收尺度选择等机制原因。单次实到不检验经历出窗后再次接收事实、隐条件历史差或切换恢复。','',
    '每臂最大法方程相对残差：'+ '；'.join(f'{names[k]} {v["max_normal_residual"]:.6f}' for k,v in base.items())+'。评分代码用独立解析数组枚举两个分派，概率平均与完整动作差平方风险差一致至 1.43×10⁻¹⁴；此核验不生成面板的未执行后果。','',
    '本地复算：先以具有官方物理依赖的环境运行 collect.py，或直接使用随附 factual.npz（32 个初态、动作分派、真实 RGB、本体、接触和模拟器状态）；然后在 camera 环境运行 run.py，最后 verify_estimator.py。run.py --score-only 从已存逐根值重算区间；追加臂使用 --joint --reader <joint_step 权重文件>，重算对应区间加 --score-only。读根只接收实际到达及已执行动作，模拟器内部状态不输入预测器。逐根文件含分派、CG 误差、条件增益和总/视觉/本体真实端点误差，states.pt 为每根已提交状态。完整宿主权重、编码器和 reader 权重需按上游发布及同轮训练产物提供；本实验不重训。']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()
