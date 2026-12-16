# so101-pi05-datacentric-vla

[中文](README.md) | **English**

Data-centric & model-side fine-tuning of **`π0.5` (LoRA `r=16`, 0.18% trainable params)** on a **SO-101 6-DoF** dual-camera arm (`side` + `eye_in_hand`, 640×480 @ 30 Hz): starting from **idle-frame curation → zero-leakage `q02/q98` normalization → targeted wrist-rotation data (`V0 → V2 → V3`)**, and extending on the exact same dataset to **VLM backbone freezing (`Exp 8`)** and **execution-horizon weighted flow-matching loss (`Exp 9 · Temporal ×2`)**, backed by **254 logged real-world closed-loop trials** and strictly unseen offline benchmarks.

**196 Curated Demos · 254 Real-Robot Trials · Single RTX 4090 (24 GB)**

![SO-101 pi05 V3 Pure Closed-Loop 4-Grid](figures/v3_real_robot_4grid.gif)

> **Demo Media**: 4 pure closed-loop side-view rollouts (`exec=12`, zero open-loop `unfold`, 4× speed). Full **52-second HD telemetry showcase** (`V0 vs V3` startup A/B, live 30 Hz joint curves, dual-cam disturbance recovery): [`figures/so101_pi05_showcase_52s.mp4`](figures/so101_pi05_showcase_52s.mp4) · 4-grid HD MP4: [`figures/v3_real_robot_4grid.mp4`](figures/v3_real_robot_4grid.mp4).

| Public Artifact | Link & Summary |
|---|---|
| **Curated Dataset (LeRobot v3.0)** | [`gloriaHM/so101-pi05-datacentric-v3`](https://huggingface.co/datasets/gloriaHM/so101-pi05-datacentric-v3) (196 episodes, 43,904 frames, 23.2% idle trimmed, 1:1 balanced) |
| **Best Adapter · Exp 9 `Temporal ×2` (`024395`)** | [`gloriaHM/so101-pi05-lora-v3-temporal12`](https://huggingface.co/gloriaHM/so101-pi05-lora-v3-temporal12) (30.3 MB LoRA, 2× loss weight on first 12 executed steps, **68.2% real box-in**) |
| **V3 Original LoRA (`024395`, Ep5.0)** | [`gloriaHM/so101-pi05-lora-v3`](https://huggingface.co/gloriaHM/so101-pi05-lora-v3) (30.3 MB adapter with train-only `q02/q98` normalizer) |
| **Compute & Hardware** | Zhixingyun RTX 4090 24 GB (mean `365 ms` infer, `469–473 ms` RTT) + macOS 30 Hz closed-loop SO-101 |

---

## 1. Model-Side Ablations (`Exp 8 & Exp 9`, 2026-12-16 · 3-Slot Hot-Swap)

Keeping the dataset (196 demos), seed, normalizer, learning rate (`1.5e-5`), and total steps (`24,395`, Epoch 5.0) strictly identical to `V3`, we evaluated two controlled model-side modifications both offline (10 strictly unseen trajectories, 586 frames + 48-frame language probe) and online via single-GPU 3-slot SHA256-verified hot-swapping (1,950 cloud calls, 0 slot mismatches):

| Model (`024395`, Ep5.0) | Offline `Exec-12` MAE ↓ | Real Trials (4 Cases) | Target Acc | Grasp Rate | **Box-In (95% Wilson CI)** | 4-Case Macro | `P(Box\|Grasp)` | Startup Med |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Exp 9 · Temporal ×2`** (`2×` steps 1–12) | **2.511°** | 22 | **100.0%** (22/22) | **68.2%** (15/22) | **68.2%** (15/22, `[47.3, 83.6]`) | **65.8%** | **100.0%** (15/15) | 9.0 st |
| `V3 Original` (Joint VLM + Action LoRA) | 2.568° | 22 | **100.0%** (22/22) | 54.5% (12/22) | 45.5% (10/22, `[26.9, 65.3]`) | 44.2% | 83.3% (10/12) | **8.0 st** |
| `Exp 8 · Frozen VLM` (Action LoRA only) | 2.843° | 25 | 80.0% (20/25) | 28.0% (7/25) | 16.0% (4/25, `[6.4, 34.7]`) | 14.9% | 57.1% (4/7) | 9.0 st |

![Exp 8-9 Three-Model Offline and Real-Robot Ablation](figures/fig4_exp8_9_three_models.png)

**Key Findings (Exp 8 & Exp 9)**:
- **Strict offline-to-real monotonic alignment**: Offline `Exec-12 MAE` (`2.511° < 2.568° < 2.843°`) translates directly into real-robot Box-In (`68.2% > 45.5% > 16.0%`) and equal-weight 4-case macro Box-In (`65.8% > 44.2% > 14.9%`).
- **Execution-horizon weighting (`Temporal ×2`)**: Weighting the 12 executed steps at `2.0×` (vs `1.0×` for future steps `13–50`) reduced `Exec-12 MAE` across **10/10 unseen trajectories, 4/4 cases, and 6/6 joints** without degrading 50-step `Chunk-50 MAE` (`4.928°`). On hardware, it outperformed concurrent `V3` by **+22.7 pp** (`15/22 vs 10/22`, winning 3/4 cases and tying `bear/swap` at `1/5`, `P(Box|Grasp) = 100%`, two-sided Fisher `p = 0.223`; reported conservatively as a strong observed gain given `N = 22/group`) and significantly outperformed `Frozen VLM` (**+52.2 pp**, two-sided Fisher **`p = 0.00037`**).
- **Freezing PaliGemma VLM (`Frozen VLM`) reveals majority-prior collapse**: Removing the 36 VLM LoRA modules (`-24.4%` trainable params) collapsed offline target-switching `shoulder_pan` separation by **`-69.6%` (`3.580° → 1.087°`)**. On the real robot, joint-LoRA models selected the right target **44/44 (100%)**, whereas `Frozen VLM` dropped to **20/25 (80.0%, Fisher `p = 0.0047`)**—and **all 5 target errors occurred on the minority-class snail** (`bear 13/13 = 100%` vs `snail 7/12 = 58.3%`, two-sided Fisher **`p = 0.0149`**).
- **Zero-shot language probe dissociation (9 real trials on `Temporal ×2`, `std` layout)**: Full paraphrase `"Put the black and white panda into the blue container"` achieved `2/2` grasp (`[3, 2]`), destination-bearing short prompt `"green toy into box"` achieved `5/5` target (`2/5` box-in, `[3, 3, 1, 1, 1]`), while destination-free ultra-short `"pick up the cute panda"` went to the wrong object `0/2` (`[0, 0]`)—mirroring the offline probe's `+2.0 pp` paraphrase vs `-10.5 pp` short-prompt split.

> Full Exp 8–9 reports & data: [`benchmarks/v3_three/README.md`](benchmarks/v3_three/README.md) · [`benchmarks/v3_three/real_robot_eval.md`](benchmarks/v3_three/real_robot_eval.md) · [`docs/eval_report_v3_three.md`](docs/eval_report_v3_three.md) · [`evaluation_data/20261216_v3_three.csv`](evaluation_data/20261216_v3_three.csv).

---

## 2. Data-Centric Evolution (`Exp 1–6`, 176 Real-Robot Trials · `V0 → V2 → V3`)

In the main pure closed-loop A/B (`Exp 5`: `V3 N=22` vs `V0 N=23`):

| Metric | V0 Baseline (95% Wilson CI) | V3 Curated (95% Wilson CI) | Observed Δ (Bootstrap 95% CI) | Exact Test | Interpretation |
|---|---|---|---|---|---|
| **Grasp Success (`≥2`)** | 65.2% (15/23, `[44.9, 81.2]`) | **77.3%** (17/22, `[56.6, 89.9]`) | **+12.1 pp** (`[-14.6, +38.5]`) | Fisher `p=0.514` · McNemar `p=0.453` | Positive observed gain |
| **Box-In Success (`=3`)** | 52.2% (12/23, `[33.0, 70.8]`) | **63.6%** (14/22, `[43.0, 80.3]`) | **+11.4 pp** (`[-16.0, +38.5]`) | Fisher `p=0.550` · McNemar `p=0.219` | Positive observed gain |
| **Conditional Placement `P(Box\|Grasp)`** | 80.0% (12/15, `[54.8, 93.0]`) | **82.4%** (14/17, `[59.0, 93.8]`) | **+2.4 pp** (`[-23.5, +28.2]`) | Fisher `p=1.000` | Modest transport gain |
| **Long Startup Stall (`≥30` steps)** | 26.1% (6/23, `[12.5, 46.5]`) | **0.0%** (0/22, `[0.0, 14.9]`) | **-26.1 pp** (`[-43.5, -8.7]`) | **Fisher `p=0.022`** | **Significant (`p<0.05`)** |
| **Startup Median Steps** | 20.0 (IQR 13.0–29.5) | **8.0** (IQR 7.0–10.0) | **-60% (`2.5×` faster)** | **MWU `p=0.00004`** | **Significant (`p<0.001`)** |

![V0 to V2 to V3 Evolution](figures/fig1_v0_v2_v3_evolution.png)
![Startup Trajectories and 4-Bucket Breakdown](figures/fig2_startup_and_buckets.png)
![Zero-Shot Language Generalization and Workspace Envelope](figures/fig3_generalization_and_boundary.png)

> Full Exp 1–6 ledger & statistics: [`benchmarks/ablation/exp5_statistical_summary.md`](benchmarks/ablation/exp5_statistical_summary.md) · [`docs/full_experiment_log.md`](docs/full_experiment_log.md).

---

## 3. Engineering Highlights

- **Data Curation (`curation/`)**: Trimmed 23.2% leading/trailing idle frames and audited terminal frames, eliminating startup hesitation (`26.1% → 0%`, `p = 0.022`).
- **Zero-Leakage Normalization & Loss Weighting (`training/`)**: Episode-level split with train-only `q02/q98` percentiles, gentle `√` 4-case balancing, 59 targeted wrist-rotation demos, plus `temporal12.py` for clean execution-horizon weighted Flow Matching loss.
- **Verified Multi-LoRA Hot-Swap Server (`serving/`)**: Single shared 4B base + independent per-slot normalizers, millisecond `/switch`, startup integrity gates, and per-chunk `adapter_sha256` verification.
- **Closed-Loop Safety Harness (`robot_eval/`)**: Read-only preflight checks, lead/lag e-stop guards, automatic fold-back, and structured trial logging.

---

## 4. Remaining Bottlenecks & Next Steps

| Bottleneck | Observed Behavior | Next Direction |
|---|---|---|
| **Swapped Panda (`bear/swap`)** | Shared hard case across all 3 models (`≤20%` box-in) | Combine `Temporal ×2` with joint weighting (`wrist_roll` + `gripper`) & collect 15–20 swapped-panda wrist-roll demos |
| **Clipped/Destination-Free Prompts** | Full paraphrases succeed; `"pick up the cute panda"` mis-targets `0/2` on `Temporal ×2` | Add online English paraphrase / short-prompt augmentation during training |
| **Dynamic Disturbance (`1/3`)** | 3/3 re-tracked; OOD shifts exceed training envelope | Collect 20–30 DAgger lift-and-realign demos + explore fewer flow-matching denoising steps & async chunk execution |

---

## 5. One-Command Reproduction (`make verify`)

All **254 anonymized real-robot trials** (`evaluation_data/anonymized_results.jsonl` + `evaluation_data/20261216_v3_three.csv`) and offline benchmarks ship inside this repo—no external logs or GPU required:

```bash
pip install -r requirements.txt   # numpy + pillow only

make reproduce   # Recompute Exp 1–9 statistical benchmarks + regenerate all 4 paper PNG figures
make test        # Run CPU unit tests (normalization, leakage prevention, adapter switching, Exp 5 & 8–9 stats)
make dashboard   # Launch zero-dependency local interactive dashboard (254 trials) at http://127.0.0.1:8080
make verify      # Run tests + full reproduction + syntax & dashboard checks
```

---

## Acknowledgments

Built on [HuggingFace LeRobot](https://github.com/huggingface/lerobot) (Apache-2.0) and `lerobot/pi05_base`. Data curation, execution-horizon loss weighting, single-base multi-LoRA serving, macOS safety harness, statistical benchmarks, and dashboard were implemented independently for this project.
