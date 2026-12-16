# Exp 5 Statistical Summary (`V3 N=22` vs `V0 N=23`, Pure Closed-Loop)

Generated reproducibly from `evaluation_data/anonymized_results.jsonl` via `python analysis/statistical_analysis.py` (`make reproduce`).

## 1. Overall Metrics with 95% Wilson CIs, Bootstrap Δ CIs & Exact Significance Tests

| Metric | V0 (95% Wilson CI) | V3 (95% Wilson CI) | Observed Δ (Bootstrap 95% CI) | Fisher Exact p | McNemar p (16 strict pairs) | Status |
|---|---|---|---|---:|---:|---|
| Grasp Success (>=2) | 65.2% (15/23, [44.9%, 81.2%]) | 77.3% (17/22, [56.6%, 89.9%]) | +12.1 pp ([-14.6, +38.5] pp) | 0.5136 | 0.4531 (5:2) | Observed trend (CI crosses 0) |
| Box-In Task Success (=3) | 52.2% (12/23, [33.0%, 70.8%]) | 63.6% (14/22, [43.0%, 80.3%]) | +11.5 pp ([-16.0, +38.5] pp) | 0.5499 | 0.2188 (5:1) | Observed trend (CI crosses 0) |
| Conditional Placement P(box-in | grasp) | 80.0% (12/15, [54.8%, 93.0%]) | 82.3% (14/17, [59.0%, 93.8%]) | +2.4 pp ([-23.5, +28.2] pp) | 1.0000 | — | Observed trend (CI crosses 0) |
| Long Startup Stall (>=30 steps) | 26.1% (6/23, [12.6%, 46.5%]) | 0.0% (0/22, [0.0%, 14.9%]) | -26.1 pp ([-43.5, -8.7] pp) | 0.0216 | 0.1250 (0:4) | **Statistically significant (p<0.05)** |
| Startup Median Steps | 20.0 (IQR 11.0–31.5) | **8.0** (IQR 7.0–9.8) | -12.0 steps (-60%, **2.5×**, boot [-17.0, -5.0]) | MWU 0.00004 | perm 0.00035 | **Statistically significant (p<0.001)** |

## 2. Per-Bucket Breakdown & 4-Bucket Equal-Weight Macro Average

| Bucket | V0 Grasp / Box / Cond. Place | V3 Grasp / Box / Cond. Place | V0 Med Startup | V3 Med Startup |
|---|---|---|---:|---:|
| `bear/std` | 40% / 40% / 100% (2/2) | 80% / 40% / 50% (2/4) | 19.0 | 7.0 |
| `bear/swap` | 83% / 50% / 60% (3/5) | 50% / 50% / 100% (3/3) | 8.0 | 7.5 |
| `snail/std` | 67% / 50% / 75% (3/4) | 80% / 60% / 75% (3/4) | 20.0 | 8.0 |
| `snail/swap` | 67% / 67% / 100% (4/4) | 100% / 100% / 100% (6/6) | 31.5 | 7.5 |
| **4-Bucket Macro Avg** | 64.2% / 51.7% | **77.5%** (+13.3 pp, strat CI [-10.8, +36.7]) / **62.5%** (+10.8 pp, strat CI [-15.8, +38.3]) | — | — |
