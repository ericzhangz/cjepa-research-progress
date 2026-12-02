# Matched factual reception report

One finite report of two separately trained programs on the same recorded activities. Each original/paired goal and each physical episode is retained. Positive late-minus-early NLL favors early.

| Goal | Model | Program | Episodes | NLL | Root NLL | Block NLL | Three-class Brier |
|---|---|---|---:|---:|---:|---:|---:|
| original | matched_early | matched_early | 4 | 0.63510171 | 0.58200099 | 0.05310073 | 0.40257514 |
| paired | matched_early | matched_early | 4 | 0.90304055 | 0.86145600 | 0.04158455 | 0.68843213 |
| original | matched_early | zero_write | 4 | 0.59782111 | 0.54666948 | 0.05115163 | 0.37045182 |
| paired | matched_early | zero_write | 4 | 0.93947318 | 0.89618740 | 0.04328577 | 0.72235302 |
| original | matched_late | matched_late | 4 | 0.63505636 | 0.58195574 | 0.05310062 | 0.40253633 |
| paired | matched_late | matched_late | 4 | 0.90309964 | 0.86151521 | 0.04158443 | 0.68849021 |
| original | matched_late | zero_write | 4 | 0.59782111 | 0.54666948 | 0.05115163 | 0.37045182 |
| paired | matched_late | zero_write | 4 | 0.93947318 | 0.89618740 | 0.04328577 | 0.72235302 |
| original | shared | clock | 4 | 0.48360664 | 0.43942601 | 0.04418063 | 0.29044436 |
| paired | shared | clock | 4 | 0.66825042 | 0.61760453 | 0.05064589 | 0.49026373 |

Three-class counts are [already hit, first hit in next block, still absent].

| Goal | Physical episodes | Episodes ever hit | Roots | Class counts |
|---|---:|---:|---:|---|
| original | 4 | 4 | 280 | [200, 4, 76] |
| paired | 4 | 0 | 280 | [0, 0, 280] |

| Episode | Goal kind | Goal source | Early NLL | Late NLL | Late − early | Root difference | Block difference |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1571 | original | 1571 | 0.62847163 | 0.62847566 | +0.00000403 | +0.00000398 | +0.00000005 |
| 1572 | original | 1572 | 0.73719957 | 0.73702857 | -0.00017100 | -0.00017084 | -0.00000015 |
| 1573 | original | 1573 | 0.56990591 | 0.56991341 | +0.00000750 | +0.00000778 | -0.00000028 |
| 1574 | original | 1574 | 0.60482975 | 0.60480779 | -0.00002196 | -0.00002190 | -0.00000006 |
| 1571 | paired | 1572 | 0.95681523 | 0.95680805 | -0.00000718 | -0.00000581 | -0.00000137 |
| 1572 | paired | 1571 | 0.85369710 | 0.85391435 | +0.00021725 | +0.00021385 | +0.00000340 |
| 1573 | paired | 1574 | 0.90167794 | 0.90165135 | -0.00002659 | -0.00002462 | -0.00000197 |
| 1574 | paired | 1573 | 0.89997193 | 0.90002480 | +0.00005288 | +0.00005343 | -0.00000055 |

Exchange-pair differences average both physical episodes and both goal cases equally.

| Goal-source pair | Physical episodes | Goal cases | Late − early NLL | Root difference | Block difference |
|---|---|---:|---:|---:|---:|
| [1571, 1572] | [1571, 1572] | 4 | +0.00001078 | +0.00001029 | +0.00000048 |
| [1573, 1574] | [1573, 1574] | 4 | +0.00000296 | +0.00000367 | -0.00000071 |

Two-receipt differences below are averaged over the retained physical episodes; positive score difference favors the factual second gain.

| Model | Goal | First receipt | Gain difference L2 | Received difference L2 | Query-root difference L2 | Replaced − factual NLL |
|---|---|---:|---:|---:|---:|---:|
| matched_early | original | 1 | 1.0128812e-07 | 1.2731047e-06 | 1.275175e-06 | +2.9802322e-08 |
| matched_early | original | 18 | 2.1849718e-07 | 1.7120239e-06 | 1.7301164e-06 | +1.4901161e-08 |
| matched_early | original | 36 | 3.4919506e-07 | 1.3003458e-06 | 1.3184336e-06 | +0 |
| matched_early | original | 53 | 2.3057483e-06 | 1.6229931e-06 | 1.7105299e-06 | +2.9802322e-08 |
| matched_early | paired | 1 | 1.1293068e-07 | 1.0191363e-06 | 1.0238125e-06 | +4.4703484e-08 |
| matched_early | paired | 18 | 1.986295e-07 | 1.3574626e-06 | 1.3756787e-06 | +0 |
| matched_early | paired | 36 | 5.3358429e-07 | 1.3571477e-06 | 1.3978205e-06 | +0 |
| matched_early | paired | 53 | 2.818033e-06 | 1.3583745e-06 | 1.4488403e-06 | -2.9802322e-08 |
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
| matched_early | original | 1 | +4.4703484e-08 | +0 | -1.4901161e-08 |
| matched_early | original | 18 | +1.4901161e-08 | +0 | +0 |
| matched_early | original | 36 | +0 | +0 | +0 |
| matched_early | original | 53 | +2.9802322e-08 | +0 | +0 |
| matched_early | paired | 1 | +4.4703484e-08 | +0 | +0 |
| matched_early | paired | 18 | +0 | +0 | +0 |
| matched_early | paired | 36 | +0 | +0 | +0 |
| matched_early | paired | 53 | -2.9802322e-08 | +0 | +0 |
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
