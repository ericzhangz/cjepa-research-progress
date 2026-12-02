# Matched factual reception report

One finite report of two separately trained programs on the same recorded activities. Each original/paired goal and each physical episode is retained. Positive late-minus-early NLL favors early.

| Goal | Model | Program | Episodes | NLL | Root NLL | Block NLL | Three-class Brier |
|---|---|---|---:|---:|---:|---:|---:|
| original | matched_early | matched_early | 16 | 0.60637123 | 0.55633375 | 0.05003749 | 0.38231446 |
| paired | matched_early | matched_early | 16 | 0.84986665 | 0.80834593 | 0.04152072 | 0.63575362 |
| original | matched_early | zero_write | 16 | 0.60150878 | 0.55234217 | 0.04916661 | 0.37851249 |
| paired | matched_early | zero_write | 16 | 0.90223602 | 0.86016696 | 0.04206907 | 0.68614126 |
| original | matched_late | matched_late | 16 | 0.60633901 | 0.55630165 | 0.05003737 | 0.38228759 |
| paired | matched_late | matched_late | 16 | 0.84990141 | 0.80838012 | 0.04152129 | 0.63578581 |
| original | matched_late | zero_write | 16 | 0.60150878 | 0.55234217 | 0.04916661 | 0.37851249 |
| paired | matched_late | zero_write | 16 | 0.90223602 | 0.86016696 | 0.04206907 | 0.68614126 |
| original | shared | clock | 16 | 0.49674984 | 0.45302602 | 0.04372382 | 0.31073785 |
| paired | shared | clock | 16 | 0.71461069 | 0.66363729 | 0.05097340 | 0.50692095 |

Three-class counts are [already hit, first hit in next block, still absent].

| Goal | Physical episodes | Episodes ever hit | Roots | Class counts |
|---|---:|---:|---:|---|
| original | 16 | 14 | 1120 | [692, 14, 414] |
| paired | 16 | 1 | 1120 | [69, 1, 1050] |

| Episode | Goal kind | Goal source | Early NLL | Late NLL | Late − early | Root difference | Block difference |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1575 | original | 1575 | 0.69029032 | 0.69020409 | -0.00008622 | -0.00008651 | +0.00000028 |
| 1576 | original | 1576 | 0.61126274 | 0.61123992 | -0.00002282 | -0.00002348 | +0.00000066 |
| 1577 | original | 1577 | 0.60827183 | 0.60826164 | -0.00001019 | -0.00001008 | -0.00000011 |
| 1578 | original | 1578 | 0.52098082 | 0.52098298 | +0.00000216 | +0.00000213 | +0.00000004 |
| 1579 | original | 1579 | 0.60767322 | 0.60769365 | +0.00002043 | +0.00002114 | -0.00000071 |
| 1580 | original | 1580 | 0.67215616 | 0.67223212 | +0.00007597 | +0.00007654 | -0.00000057 |
| 1581 | original | 1581 | 0.67020748 | 0.67016568 | -0.00004180 | -0.00004155 | -0.00000025 |
| 1582 | original | 1582 | 0.60123528 | 0.60119381 | -0.00004147 | -0.00004098 | -0.00000048 |
| 1583 | original | 1583 | 0.51150744 | 0.51144581 | -0.00006163 | -0.00006006 | -0.00000156 |
| 1584 | original | 1584 | 0.58532570 | 0.58531241 | -0.00001328 | -0.00001309 | -0.00000019 |
| 1585 | original | 1585 | 0.49612268 | 0.49609016 | -0.00003251 | -0.00003359 | +0.00000107 |
| 1586 | original | 1586 | 0.67254889 | 0.67239532 | -0.00015357 | -0.00015338 | -0.00000019 |
| 1587 | original | 1587 | 0.68159893 | 0.68159991 | +0.00000098 | +0.00000065 | +0.00000033 |
| 1588 | original | 1588 | 0.54319633 | 0.54312110 | -0.00007523 | -0.00007488 | -0.00000035 |
| 1589 | original | 1589 | 0.59766340 | 0.59760102 | -0.00006239 | -0.00006239 | +0.00000001 |
| 1590 | original | 1590 | 0.63189854 | 0.63188458 | -0.00001395 | -0.00001411 | +0.00000015 |
| 1575 | paired | 1576 | 0.94286492 | 0.94292622 | +0.00006130 | +0.00005866 | +0.00000264 |
| 1576 | paired | 1575 | 0.83073432 | 0.83075745 | +0.00002313 | +0.00002294 | +0.00000019 |
| 1577 | paired | 1578 | 0.86462605 | 0.86471988 | +0.00009384 | +0.00009324 | +0.00000059 |
| 1578 | paired | 1577 | 0.85236289 | 0.85240450 | +0.00004161 | +0.00004162 | -0.00000001 |
| 1579 | paired | 1580 | 0.57136400 | 0.57135168 | -0.00001232 | -0.00001156 | -0.00000076 |
| 1580 | paired | 1579 | 0.80036541 | 0.80037984 | +0.00001443 | +0.00001312 | +0.00000131 |
| 1581 | paired | 1582 | 0.78904030 | 0.78900933 | -0.00003097 | -0.00003028 | -0.00000069 |
| 1582 | paired | 1581 | 0.85732761 | 0.85729764 | -0.00002997 | -0.00003152 | +0.00000155 |
| 1583 | paired | 1584 | 0.92657766 | 0.92669085 | +0.00011320 | +0.00011282 | +0.00000038 |
| 1584 | paired | 1583 | 0.87392149 | 0.87389950 | -0.00002200 | -0.00002187 | -0.00000013 |
| 1585 | paired | 1586 | 0.87330153 | 0.87339041 | +0.00008887 | +0.00008897 | -0.00000009 |
| 1586 | paired | 1585 | 1.12287389 | 1.12303420 | +0.00016031 | +0.00015770 | +0.00000261 |
| 1587 | paired | 1588 | 0.66364208 | 0.66361190 | -0.00003017 | -0.00003017 | +0.00000000 |
| 1588 | paired | 1587 | 0.76053914 | 0.76051317 | -0.00002597 | -0.00002794 | +0.00000197 |
| 1589 | paired | 1590 | 0.89457979 | 0.89461200 | +0.00003221 | +0.00003250 | -0.00000029 |
| 1590 | paired | 1589 | 0.97374530 | 0.97382392 | +0.00007862 | +0.00007878 | -0.00000016 |

Exchange-pair differences average both physical episodes and both goal cases equally.

| Goal-source pair | Physical episodes | Goal cases | Late − early NLL | Root difference | Block difference |
|---|---|---:|---:|---:|---:|
| [1575, 1576] | [1575, 1576] | 4 | -0.00000615 | -0.00000710 | +0.00000094 |
| [1577, 1578] | [1577, 1578] | 4 | +0.00003186 | +0.00003173 | +0.00000013 |
| [1579, 1580] | [1579, 1580] | 4 | +0.00002463 | +0.00002481 | -0.00000018 |
| [1581, 1582] | [1581, 1582] | 4 | -0.00003605 | -0.00003608 | +0.00000003 |
| [1583, 1584] | [1583, 1584] | 4 | +0.00000407 | +0.00000445 | -0.00000038 |
| [1585, 1586] | [1585, 1586] | 4 | +0.00001578 | +0.00001492 | +0.00000085 |
| [1587, 1588] | [1587, 1588] | 4 | -0.00003260 | -0.00003309 | +0.00000049 |
| [1589, 1590] | [1589, 1590] | 4 | +0.00000862 | +0.00000869 | -0.00000007 |

Two-receipt differences below are averaged over the retained physical episodes; positive score difference favors the factual second gain.

| Model | Goal | First receipt | Gain difference L2 | Received difference L2 | Query-root difference L2 | Replaced − factual NLL |
|---|---|---:|---:|---:|---:|---:|
| matched_early | original | 1 | 6.2323798e-08 | 9.0098989e-07 | 9.0321785e-07 | -7.4505806e-09 |
| matched_early | original | 18 | 1.8483596e-07 | 1.1944381e-06 | 1.2114565e-06 | -7.4505806e-09 |
| matched_early | original | 36 | 6.0397927e-07 | 1.6523885e-06 | 1.702645e-06 | +1.4901161e-08 |
| matched_early | original | 53 | 1.1591757e-06 | 1.5285738e-06 | 1.6338312e-06 | +0 |
| matched_early | paired | 1 | 5.8904549e-08 | 6.4748814e-07 | 6.4729594e-07 | -1.1175871e-08 |
| matched_early | paired | 18 | 2.1955072e-07 | 1.2973167e-06 | 1.3244945e-06 | +0 |
| matched_early | paired | 36 | 6.1925835e-07 | 1.4385269e-06 | 1.4737195e-06 | +2.2351742e-08 |
| matched_early | paired | 53 | 1.3195259e-06 | 1.5528924e-06 | 1.6502794e-06 | -3.7252903e-09 |
| matched_late | original | 1 | 0 | 0 | 0 | +0 |
| matched_late | original | 18 | 0 | 0 | 0 | +0 |
| matched_late | original | 36 | 0 | 0 | 0 | +0 |
| matched_late | original | 53 | 0 | 0 | 0 | +0 |
| matched_late | paired | 1 | 0 | 0 | 0 | +0 |
| matched_late | paired | 18 | 0 | 0 | 0 | +0 |
| matched_late | paired | 36 | 0 | 0 | 0 | +0 |
| matched_late | paired | 53 | 0 | 0 | 0 | +0 |

At the immediate query, restore the received visual token or the query-state input separately. Both come from the factual second gain. The interaction is the remaining change when both are restored. Positive values lower NLL relative to the replaced gain. Crossed inputs are internal interventions.

| Model | Goal | First receipt | Visual only | State only | Interaction |
|---|---|---:|---:|---:|---:|
| matched_early | original | 1 | -7.4505806e-09 | -1.4901161e-08 | +1.4901161e-08 |
| matched_early | original | 18 | -7.4505806e-09 | +0 | +0 |
| matched_early | original | 36 | +1.4901161e-08 | +7.4505806e-09 | -7.4505806e-09 |
| matched_early | original | 53 | +0 | +0 | +0 |
| matched_early | paired | 1 | -1.1175871e-08 | +0 | +0 |
| matched_early | paired | 18 | +3.7252903e-09 | -3.7252903e-09 | +0 |
| matched_early | paired | 36 | +1.8626451e-08 | +0 | +3.7252903e-09 |
| matched_early | paired | 53 | +3.7252903e-09 | +0 | -7.4505806e-09 |
| matched_late | original | 1 | +0 | +0 | +0 |
| matched_late | original | 18 | +0 | +0 | +0 |
| matched_late | original | 36 | +0 | +0 | +0 |
| matched_late | original | 53 | +0 | +0 | +0 |
| matched_late | paired | 1 | +0 | +0 | +0 |
| matched_late | paired | 18 | +0 | +0 | +0 |
| matched_late | paired | 36 | +0 | +0 | +0 |
| matched_late | paired | 53 | +0 | +0 | +0 |

Per-episode baseline tables, Brier differences and all separate score components are in report.json. Individual scores are in rows.jsonl; four predeclared two-receipt interventions per goal/model are in paired_receipts.jsonl.

The clock uses all fit episodes and both goals equally, with one prediction per clock shared by original/paired cases, and Bernoulli Krichevsky–Trofimov half-count root/risk-set estimates; raw0 already-hit probability is exactly zero. No dev/holdout statistic chooses the clock or a checkpoint. Literal zero_write uses the same adapted physical host and calibrated head, source.base directly, without an S query write.

Public encoding and both programs use the same SDPBackend.MATH context as training and the native deployment.

Root plus conditional-block NLL is a repeated-read proper three-class score, not a single joint trajectory likelihood. The next hazard conditions on recorded controls, which may include feedback; it is not a previously issued open-loop forecast. Paired-goal labels are retrospective labels of the same behavior, not trajectories generated under a different goal. Multiple roots and goals do not create independent physical episodes.

The two-receipt comparison holds the second image and non-gain context fixed. Committed query state may differ only as a descendant of the second received z. Scores identify this internal path, not optimal early necessity, a unique causal attribution, or closed-loop success.
