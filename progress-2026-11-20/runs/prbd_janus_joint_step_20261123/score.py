import json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding='utf8'))
train=read(here/'training.json')
old=read(here.parent/'prbd_janus_single_track_20261123'/'scores.json')
runs={'宿主':old['frozen'],'仅读端梯度':old['one_reader_step'],'完整隐式梯度':read(here/'logged_val.json')}
summary={}
for label,rows in runs.items():
    arms={l:np.array([r['scores'][l]['MSE'] for r in rows.values()]) for l in ('first0','first1','00','10','01','11')}
    summary[label]={'endpoint_means':{k:x.mean(0).tolist() for k,x in arms.items()},
                    '11_vs_00_gain':(arms['00']-arms['11']).mean(0).tolist(),
                    '11_vs_00_improves':(arms['11']<arms['00']).sum(0).tolist()}
baseline=read(here.parent/'prbd_janus_finite_write_20261123'/'results.json')['roots']
panels={'宿主':{k:np.array([r[k]['contrast_sse'] for r in baseline]) for k in ('omit','finite')}}
for label,name in [('仅读端梯度','contact8_reader_only.json'),('完整隐式梯度','contact8.json')]:
    rows=read(here/name)
    panels[label]={k:np.array([r['arms'][kk]['contrast_SSE'] for r in rows]) for k,kk in [('omit','omit'),('finite','write')]}
for k,p in panels.items():
    summary[k]['contrast_sse']={label:x.sum(0).tolist() for label,x in p.items()}
    summary[k]['contrast_recovery_pct']=(100*(1-p['finite'].sum(0)/p['omit'].sum(0))).tolist()
    summary[k]['contrast_improved']=(p['finite']<p['omit']).sum(0).tolist()
(here/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
fmt=lambda a:' / '.join(f'{x:.5f}' for x in a)
lines=['# 两次真实写入的完整训练梯度与截断梯度：同预算比较','',
'使用相同四个普通官方训练 episode、两处真实到达、两处实际 H1–H4 端点监督。同一初值、404 个末块 FF LayerNorm scale、相同求解与一次全批 SGD。数据与计算口径见 PROTOCOL.md。完整梯度的每步成本比仅读端高，匹配的是样本、优化步数及参数，不是墙钟时间或 FLOP。先前已看过这些诊断面板；本次是固定协议归因，不是新独立确认。','',
'固定状态时直接梯度范数 '+f"{train['direct_norm']:.7f}"+'，与存档仅读端梯度逐参数最大差 '+f"{train['reader_reference_max_difference']:.4g}"+'。第一次与第二次写入对参数的隐式信用，其向量范数分别 '+f"{train['credit_first_norm']:.7f} / {train['credit_second_norm']:.7f}"+'（为每次对参数的偏导经后续信用加权；第一次包含第二笔经旧态传回的信用）。两项隐式信用向量和范数 '+f"{train['credit_sum_norm']:.7f}"+'；完整梯度范数 '+f"{train['complete_norm']:.7f}"+'，与仅读端的余弦 '+f"{train['cosine_direct_complete']:.7f}"+'。普通 train000、两次写入后 H2 的一项参数方向：隐式总导数 +0.08493；两种固定差分宽度重解为 +0.09101 / +0.07829，差约 6.7% / 7.8%。第一笔单独贡献的有限差分对步宽会变号，不能宣称逐笔精确验证。详见相邻 implicit_credit 面板。对精确正规方程解的隐式导数，并非对截断 CG 算法逐操作求导。','',
'| 8段已执行普通日志；验证端点MSE(H4) | 首次省略 / 写入 | 过窗00 / 10 / 01 / 11 | 11好于00 |','|---|---|---|---:|']
for k,s in summary.items():
    b=s['endpoint_means'];lines+=['| '+k+' | '+fmt([b[l][-1] for l in ('first0','first1')])+' | '+fmt([b[l][-1] for l in ('00','10','01','11')])+' | '+str(s['11_vs_00_improves'][-1])+'/8 |']
lines+=['','| 八个有真北推与停留后继的接触根 | H1–H4 写入相对本权重省略的动作差 SSE 恢复率 (%) | H4 改善 |','|---|---|---:|']
for k,s in summary.items():lines+=['| '+k+' | '+fmt(s['contrast_recovery_pct'])+' | '+str(s['contrast_improved'][-1])+'/8 |']
s=summary['完整隐式梯度']
lines+=['','符号口径：恢复率为 100×(1−两候选动作差写入 SSE/本权重省略 SSE)。在这固定一步中，两笔真实写入的信用确实改变了优化方向；H4 写入仍未优于同权重省略，跨动作持续修订未过关。一次小更新不能确定更大预算上限。日志内 11 vs 01 的差不能充当新事实解释方向的真值。','',
'复算：依序运行相邻 finite_write 和 single_track 的基线（普通日志同处提供第一次训练回合缓存）；运行本目录 joint.py 与 score.py。训练及分根记录见 training.json、logged_val.json、contact8.json、contact8_reader_only.json、summary.json；reader_step.pt 包含这一步前后参数、直接/两笔隐式/完整梯度。']
(here/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
