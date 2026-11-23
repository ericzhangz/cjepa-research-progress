import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
d=json.loads((HERE/'scores.json').read_text())
summary={}
REPORT=['# 普通 PushT 日志：同一真实窗口、早晚两次写入与一次离线读端学习','',
'实验单位是官方验证集的八段独立 episode 编号 008–015，非此前 000–007；它们是公开验证资料，不称封闭评测。四个指定训练 episode 与验证划分不同。每段只执行日志中的一个未来程序，实验没有从缺失物理真值推算“另一个动作”。',
'','时间口径：第一次源动作为原始帧10→15。帧15后 H1–H4 比较本次写入或省略。帧30时短窗是20、25、30，源动作/后继均已出窗；帧20/25只刷新视觉，所有臂相同。对帧30的第二笔到达分别保留或省略，两次写入形成 00/10/01/11，并沿完全相同的实际命令预测帧35–50。没有把中间的移动标作物理无信息。','',
'| 读端 | 写入/读根 | H1 MSE | H2 | H3 | H4 |','|---|---|---:|---:|---:|---:|']
diff_lines=[]; esc=lambda v:' / '.join(format(x,'.5f') for x in v)
for k in ('frozen','one_reader_step'):
    data=list(d[k].values()); arm={l:np.array([v['scores'][l]['MSE'] for v in data]) for l in ('first0','first1','00','10','01','11')}
    summ={l:r.mean(0).tolist() for l,r in arm.items()}; summary[k]={'mean_MSE':summ,'gain':{}}
    for l in ('first0','first1','00','10','01','11'):
        REPORT.append('| '+k+' | '+l+' | '+' | '.join(f'{n:.6f}' for n in summ[l])+' |')
    for nm,left,right in [('第一次到达/省略','first0','first1'),('保留早先写入，暂不写第二笔','00','10'),('已有早先写入后，第二笔增益','10','11'),('同写第二笔，保留早先写入的增益','01','11'),('两笔共计','00','11')]:
        gain=arm[left]-arm[right]
        summary[k]['gain'][left+' minus '+right]={'mean':gain.mean(0).tolist(),'positive_by_H':(gain>0).sum(0).tolist()}
        diff_lines.append('| '+k+' | '+nm+' | '+esc(gain.mean(0))+' | '+str((gain[:,-1]>0).sum())+'/8 |')
    interaction=(arm['10']-arm['11'])-(arm['00']-arm['01'])
    summary[k]['risk_interaction']={'mean':interaction.mean(0).tolist(),'per_episode_H':interaction.tolist()}
    stats=[s for v in data for s in v['stats']]
    summary[k]['max_solver_resid']=max(s['normal_relative_residual'] for s in stats)
REPORT+=['','| 读端 | 配对端点风险降低，正为好 | H1 / H2 / H3 / H4 | H4 改善根 |','|---|---|---|---:|']+diff_lines
REPORT+=['','四条训练单轨上，仅已有限制态的末块 FF LayerNorm 乘数（'+str(d['step']['parameter_count'])+' 个）以两个读根的真实 H1–H4 为目标，合计一个全批 SGD 步；更新范数 '+f"{d['step']['parameter_step_norm']:.7f}"+'。部署参数固定，更新后重新计算每一笔写入。该小步在训练时停止了穿过正规方程的梯度，故明确只测读端学习，不称联合学成跨动作关系。两种权重的24次验证写入中，最大正规方程相对残差分别 '+f"{summary['frozen']['max_solver_resid']:.6g} / {summary['one_reader_step']['max_solver_resid']:.6g}"+'。','',
'帧30四臂中，10 对 00 测旧事实过窗后本身的预测效果；11 对 10 测已有旧态时第二笔事实的增量；11 对 01 比较同一新事实在保留或省略早先写入时的总差（含旧态本身的读出）。两组增量的差单列于 summary.json；它是风险交互，不能自动解释成正确的物理跨动作方向。','',
'八段日志的已执行未来覆盖为 8/8；同一履历含另一个执行程序真值 0/8；已知候选随机分配倾向 0/8。日志没有可验证的隐条件反转标签，也不能分开共享与独立物理关系。逐例、分跨度、视觉/本体 MSE 和源到达求解见 scores.json；完整协议见 PROTOCOL.md，复算用项目的 camera 环境执行本目录 run.py、summarize.py。']
(HERE/'summary.json').write_text(json.dumps(summary,indent=2))
(HERE/'REPORT.md').write_text('\n'.join(REPORT)+'\n',encoding='utf8')
