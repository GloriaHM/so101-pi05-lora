# SO-101 pi0.5 Pure Closed-Loop A/B: V2 vs V0 (44 Paired Trials)

- Total matched runs: **45** (graded: **44**, ungraded: **1**)

## 1. Overall Model Comparison

| Model     | Trials (Graded) | Target OK     | Grasp OK      | Box OK       | Aborts | Avg Dur | Avg Steps | Avg Infer | Avg max|d0| |
| --------- | --------------- | ------------- | ------------- | ------------ | ------ | ------- | --------- | --------- | ----------- |
| V0_021505 | 22 (22)         | 21/22 (  95%) | 9/22 (  41%)  | 7/22 (  32%) | 0      | 23.8s   | 300       | 366ms     | 3.99        |
| v2_019206 | 23 (22)         | 22/22 ( 100%) | 11/22 (  50%) | 7/22 (  32%) | 1      | 22.9s   | 287       | 368ms     | 4.13        |

## 2. Breakdown by Model × Task × Layout

| Model     | Task  | Layout | Graded | Target OK   | Grasp OK    | Box OK      | Aborts | Avg Dur | Avg max|d0| |
| --------- | ----- | ------ | ------ | ----------- | ----------- | ----------- | ------ | ------- | ----------- |
| V0_021505 | bear  | std    | 5/5    | 5/5 ( 100%) | 2/5 (  40%) | 2/5 (  40%) | 0      | 23.9s   | 3.52        |
| V0_021505 | bear  | swap   | 5/5    | 5/5 ( 100%) | 3/5 (  60%) | 2/5 (  40%) | 0      | 23.5s   | 4.00        |
| V0_021505 | snail | std    | 6/6    | 6/6 ( 100%) | 0/6 (   0%) | 0/6 (   0%) | 0      | 23.7s   | 4.48        |
| V0_021505 | snail | swap   | 6/6    | 5/6 (  83%) | 4/6 (  67%) | 3/6 (  50%) | 0      | 23.9s   | 3.90        |
| v2_019206 | bear  | std    | 5/6    | 5/5 ( 100%) | 3/5 (  60%) | 2/5 (  40%) | 1      | 20.3s   | 3.87        |
| v2_019206 | bear  | swap   | 5/5    | 5/5 ( 100%) | 2/5 (  40%) | 1/5 (  20%) | 0      | 23.6s   | 4.41        |
| v2_019206 | snail | std    | 6/6    | 6/6 ( 100%) | 3/6 (  50%) | 2/6 (  33%) | 0      | 23.8s   | 4.13        |
| v2_019206 | snail | swap   | 6/6    | 6/6 ( 100%) | 3/6 (  50%) | 2/6 (  33%) | 0      | 23.9s   | 4.17        |

## 4. Failure & Abort Details

| Run                                                       | Model     | Task  | Layout | Exec | Score           | Note / Abort                                                                                     |
| --------------------------------------------------------- | --------- | ----- | ------ | ---- | --------------- | ------------------------------------------------------------------------------------------------ |
| 20261214_102500_move_v2_vs_v0_cl_v2_019206_bear_std_r25   | v2_019206 | bear  | std    | 12   | ungraded        | ABORT: round=0 step=7: body tracking lag > 20.0 on elbow_flex: raw=78.22, cur=98.30, diff=-20.08 |
| 20261214_102654_move_v2_vs_v0_cl_V0_021505_bear_std_r25   | V0_021505 | bear  | std    | 12   | 1 (target_only) | -                                                                                                |
| 20261214_102855_move_v2_vs_v0_cl_V0_021505_bear_std_r25   | V0_021505 | bear  | std    | 12   | 1 (target_only) | -                                                                                                |
| 20261214_102937_move_v2_vs_v0_cl_v2_019206_bear_std_r25   | v2_019206 | bear  | std    | 12   | 2 (grasp_only)  | 抓到了猫身上的绳子入盒                                                                                      |
| 20261214_103158_move_v2_vs_v0_cl_v2_019206_bear_std_r25   | v2_019206 | bear  | std    | 12   | 1 (target_only) | -                                                                                                |
| 20261214_103247_move_v2_vs_v0_cl_V0_021505_bear_std_r25   | V0_021505 | bear  | std    | 12   | 1 (target_only) | -                                                                                                |
| 20261214_103334_move_v2_vs_v0_cl_v2_019206_bear_std_r25   | v2_019206 | bear  | std    | 12   | 1 (target_only) | -                                                                                                |
| 20261214_103634_move_v2_vs_v0_cl_v2_019206_snail_std_r25  | v2_019206 | snail | std    | 12   | 1 (target_only) | -                                                                                                |
| 20261214_103714_move_v2_vs_v0_cl_V0_021505_snail_std_r25  | V0_021505 | snail | std    | 12   | 1 (target_only) | -                                                                                                |
| 20261214_103803_move_v2_vs_v0_cl_v2_019206_snail_std_r25  | v2_019206 | snail | std    | 12   | 1 (target_only) | -                                                                                                |
| 20261214_103845_move_v2_vs_v0_cl_V0_021505_snail_std_r25  | V0_021505 | snail | std    | 12   | 1 (target_only) | -                                                                                                |
| 20261214_103923_move_v2_vs_v0_cl_v2_019206_snail_std_r25  | v2_019206 | snail | std    | 12   | 2 (grasp_only)  | -                                                                                                |
| 20261214_104001_move_v2_vs_v0_cl_V0_021505_snail_std_r25  | V0_021505 | snail | std    | 12   | 1 (target_only) | -                                                                                                |
| 20261214_104139_move_v2_vs_v0_cl_V0_021505_snail_std_r25  | V0_021505 | snail | std    | 12   | 1 (target_only) | -                                                                                                |
| 20261214_104313_move_v2_vs_v0_cl_V0_021505_snail_std_r25  | V0_021505 | snail | std    | 12   | 1 (target_only) | -                                                                                                |
| 20261214_104409_move_v2_vs_v0_cl_v2_019206_snail_std_r25  | v2_019206 | snail | std    | 12   | 1 (target_only) | -                                                                                                |
| 20261214_104444_move_v2_vs_v0_cl_V0_021505_snail_std_r25  | V0_021505 | snail | std    | 12   | 1 (target_only) | -                                                                                                |
| 20261214_104604_move_v2_vs_v0_cl_V0_021505_snail_swap_r25 | V0_021505 | snail | swap   | 12   | 1 (target_only) | -                                                                                                |
| 20261214_104854_move_v2_vs_v0_cl_v2_019206_snail_swap_r25 | v2_019206 | snail | swap   | 12   | 1 (target_only) | -                                                                                                |
| 20261214_104937_move_v2_vs_v0_cl_V0_021505_snail_swap_r25 | V0_021505 | snail | swap   | 12   | 2 (grasp_only)  | -                                                                                                |
| 20261214_105109_move_v2_vs_v0_cl_v2_019206_snail_swap_r25 | v2_019206 | snail | swap   | 12   | 1 (target_only) | -                                                                                                |
| 20261214_105249_move_v2_vs_v0_cl_v2_019206_snail_swap_r25 | v2_019206 | snail | swap   | 12   | 2 (grasp_only)  | -                                                                                                |
| 20261214_105409_move_v2_vs_v0_cl_V0_021505_snail_swap_r25 | V0_021505 | snail | swap   | 12   | 0 (fail)        | 蜗牛没有抓了熊猫                                                                                         |
| 20261214_105643_move_v2_vs_v0_cl_v2_019206_snail_swap_r25 | v2_019206 | snail | swap   | 12   | 1 (target_only) | 爪子回去盒子找蜗牛                                                                                        |
| 20261214_110004_move_v2_vs_v0_cl_v2_019206_bear_swap_r25  | v2_019206 | bear  | swap   | 12   | 1 (target_only) | -                                                                                                |
| 20261214_110121_move_v2_vs_v0_cl_v2_019206_bear_swap_r25  | v2_019206 | bear  | swap   | 12   | 1 (target_only) | -                                                                                                |
| 20261214_110251_move_v2_vs_v0_cl_v2_019206_bear_swap_r25  | v2_019206 | bear  | swap   | 12   | 2 (grasp_only)  | -                                                                                                |
| 20261214_110334_move_v2_vs_v0_cl_V0_021505_bear_swap_r25  | V0_021505 | bear  | swap   | 12   | 2 (grasp_only)  | -                                                                                                |
| 20261214_110406_move_v2_vs_v0_cl_v2_019206_bear_swap_r25  | v2_019206 | bear  | swap   | 12   | 1 (target_only) | -                                                                                                |
| 20261214_110447_move_v2_vs_v0_cl_V0_021505_bear_swap_r25  | V0_021505 | bear  | swap   | 12   | 1 (target_only) | -                                                                                                |
| 20261214_110618_move_v2_vs_v0_cl_V0_021505_bear_swap_r25  | V0_021505 | bear  | swap   | 12   | 1 (target_only) | -                                                                                                |

