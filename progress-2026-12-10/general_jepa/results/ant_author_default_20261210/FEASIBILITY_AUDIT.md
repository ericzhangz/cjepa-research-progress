# Author AntMaze feasibility audit

The direct author entry completed the fixed official IDs0–3, without changing the100-sample/max90-iteration optimizer, full fused goal, MATH attention, H23 global clock, two-block commitments or350-control deadline. The author chunk1 seed rule produced42/43/44/45. The task pack lacks an environment seed column, so the original reset(None) behavior remained in use. Total wall time was849.58seconds; all four native metrics reported failure.

Those four failures are not four valid visual feasibility results. Independent audit found valid RGB on source0, but source1–3 actual recorded RGB frames are all-zero uint8 images after advancing to the next World in the same GLFW process. Their stored physical controls, positions and proprio observations remain real, but a model receiving black images cannot establish normal visual-task capacity. The process/context transition is the current technical failure under investigation. The original files remain preserved; same-ID isolated repair is required before interpreting sources1–3.

All four tasks' checks of native bank selection and action inverse normalization passed, and full350-control serial replays reproduced every XY position, proprio observation and physical success flag exactly. Source0 also reproduced its RGB exactly. Sources1–3 correctly remain marked render mismatches rather than being passed with a relaxed image criterion. Their regenerated views differ from the stored black images. Per-task evidence is saved as `tasks/taskN_audit.json`; aggregate evidence is in `PHYSICAL_AUDIT.json`.

| Task | Solver seed | Raw controls | Native solves | Minimum actual goal distance | Recorded RGB |
|---|---:|---:|---:|---:|---|
| 0 | 42 | 350 | 37 | 2.128m | Valid; exact replay |
| 1 | 43 | 350 | 37 | 7.172m | Black; repair required |
| 2 | 44 | 350 | 37 | 7.509m | Black; repair required |
| 3 | 45 | 350 | 37 | 8.082m | Black; repair required |

Source0 is a valid failure on one original task. No larger Ant task set, threshold change, new method variant, parameter training or Ant branch acquisition was launched by this audit.
