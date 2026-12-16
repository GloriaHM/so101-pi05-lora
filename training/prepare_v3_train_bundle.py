#!/usr/bin/env python3
"""Generate exact V3 (196-ep, 5-ep, train-only q02/q98, gentle sqrt 4-bucket balanced) training bundle."""

from __future__ import annotations

import json
import os
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SCRATCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRATCH_DIR))
from merge_v3_dataset import collect_selected_specs

REF_DIR = SCRATCH_DIR / "v1_trueq_ref"
OUT_DIR = SCRATCH_DIR / "v3_bundle"
BUILT_DS_DIR = Path(str(Path(os.environ.get("SO101_WORK_DIR", ".")) / "datasets/so101_clean_v3"))

REMOTE_BASE = "/data/vla_runs/outputs/so101_clean_v3"
REPO_ID = "local/so101_clean_v3"

EPOCHS = 5
BATCH_SIZE = 8
EVAL_SPLIT = 0.11
Q_LO = 0.02
Q_HI = 0.98
SAMPLER_POWER = 0.5  # Gentle square-root 4-bucket balancing


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    selected, excluded = collect_selected_specs()

    total_frames = sum(int(e["trim_len"]) for e in selected)
    assert len(selected) == 196, f"Expected 196 eps, got {len(selected)}"
    assert total_frames == 43904, f"Expected 43904 frames, got {total_frames}"

    # Reproduce exact 智星云 make_train_eval_datasets() split
    task_to_eps: dict[str, list[int]] = {}
    for new_idx, ep in enumerate(selected):
        task_to_eps.setdefault(ep["task"], []).append(new_idx)

    train_eps: list[int] = []
    eval_eps: list[int] = []
    for eps in task_to_eps.values():
        n_eval = math.ceil(len(eps) * EVAL_SPLIT)
        n_eval = min(n_eval, len(eps) - 1)
        step = len(eps) / n_eval
        eval_set = {int(k * step) for k in range(n_eval)}
        i = 0
        while len(eval_set) < n_eval and i < len(eps):
            eval_set.add(i)
            i += 1
        train_eps.extend([eps[j] for j in range(len(eps)) if j not in eval_set])
        eval_eps.extend([eps[j] for j in sorted(eval_set)])

    train_rows = sum(int(selected[i]["trim_len"]) for i in train_eps)
    eval_rows = sum(int(selected[i]["trim_len"]) for i in eval_eps)
    steps_per_epoch = math.ceil(train_rows / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    total_rows = EPOCHS * train_rows
    eval_thresholds = [int(round(train_rows * 0.5 * k)) for k in range(1, EPOCHS * 2 + 1)]
    eval_thresholds[-1] = total_rows

    tr_ep_bal = Counter(f"{selected[i]['toy']}_{selected[i]['layout']}" for i in train_eps)
    ev_ep_bal = Counter(f"{selected[i]['toy']}_{selected[i]['layout']}" for i in eval_eps)
    tr_day_bal = Counter(selected[i]["src_tag"] for i in train_eps)
    ev_day_bal = Counter(selected[i]["src_tag"] for i in eval_eps)
    tr_frame_bal = Counter()
    for i in train_eps:
        tr_frame_bal[f"{selected[i]['toy']}_{selected[i]['layout']}"] += int(selected[i]["trim_len"])

    # Gentle square-root (p=0.5) 4-bucket balancing normalized to mean per-sample weight == 1.0
    raw_w = {k: (1.0 / float(v)) ** SAMPLER_POWER for k, v in tr_frame_bal.items()}
    norm_scale = float(train_rows) / sum(raw_w[k] * float(v) for k, v in tr_frame_bal.items())
    bucket_weights = {
        k: round(raw_w[k] * norm_scale, 6)
        for k in sorted(tr_frame_bal.keys())
    }
    effective_pct = {
        k: round(100.0 * raw_w[k] * norm_scale * tr_frame_bal[k] / float(train_rows), 2)
        for k in sorted(tr_frame_bal.keys())
    }

    # Exact train-only q02/q98 stats
    cache = {}
    s_list, a_list = [], []
    for i in train_eps:
        e = selected[i]
        ckey = (e["src_root"], e["batch"])
        if ckey not in cache:
            p = sorted((Path(e["src_root"]) / e["batch"] / "data").rglob("*.parquet"))[0]
            t = pq.read_table(p, columns=["episode_index", "observation.state", "action"])
            cache[ckey] = (
                t["episode_index"].to_numpy(),
                np.vstack(t["observation.state"].to_numpy()).astype(np.float64),
                np.vstack(t["action"].to_numpy()).astype(np.float64),
            )
        ep_arr, st_arr, ac_arr = cache[ckey]
        idxs = np.where(ep_arr == e["episode_index"])[0]
        sl = idxs[int(e["trim_start"]):int(e["trim_end"])]
        s_list.append(st_arr[sl])
        a_list.append(ac_arr[sl])

    S = np.vstack(s_list)
    A = np.vstack(a_list)
    assert len(S) == train_rows and len(A) == train_rows

    act_q02, act_q98 = np.quantile(A, [Q_LO, Q_HI], axis=0)
    st_q02, st_q98 = np.quantile(S, [Q_LO, Q_HI], axis=0)

    # Verify _clock_rows across all steps
    def _clock_rows(step: int) -> int:
        epochs_done, tail = divmod(step, steps_per_epoch)
        return train_rows * epochs_done + BATCH_SIZE * tail

    for s in range(total_steps):
        diff = _clock_rows(s + 1) - _clock_rows(s)
        expected = BATCH_SIZE if (s % steps_per_epoch) < (steps_per_epoch - 1) else (train_rows - BATCH_SIZE * (steps_per_epoch - 1))
        assert diff == expected, f"clock_rows mismatch at step {s}: {diff} != {expected}"
    assert _clock_rows(total_steps) == total_rows

    print(f"V3 Split: total={len(selected)} eps ({total_frames}f) -> train={len(train_eps)} eps ({train_rows}f), eval={len(eval_eps)} eps ({eval_rows}f)")
    print(f"  train_by_day={dict(sorted(tr_day_bal.items()))}  eval_by_day={dict(sorted(ev_day_bal.items()))}")
    print(f"  steps_per_epoch={steps_per_epoch}, {EPOCHS}ep steps={total_steps}, total_rows={total_rows}")
    print(f"  eval_thresholds={eval_thresholds}")
    print(f"  train_ep_balance={dict(sorted(tr_ep_bal.items()))}")
    print(f"  eval_ep_balance ={dict(sorted(ev_ep_bal.items()))}")
    print(f"  train_frame_bal ={dict(sorted(tr_frame_bal.items()))}")
    print(f"  sqrt_weights    ={bucket_weights}")
    print(f"  effective_pct   ={effective_pct}")
    print(f"  train_only action q02={np.round(act_q02, 3).tolist()} q98={np.round(act_q98, 3).tolist()}")
    print(f"  train_only state  q02={np.round(st_q02, 3).tolist()} q98={np.round(st_q98, 3).tolist()}")

    # 1. Build train_config.json (strictly schema-valid for draccus!)
    cfg = json.loads((REF_DIR / "train_config.json").read_text(encoding="utf-8"))
    cfg["dataset"]["repo_id"] = REPO_ID
    cfg["dataset"]["root"] = f"{REMOTE_BASE}/dataset"
    cfg["dataset"]["eval_split"] = EVAL_SPLIT
    cfg["output_dir"] = f"{REMOTE_BASE}/model"
    cfg["job_name"] = f"so101_pi05_clean196_trainonly_q02q98_sqrtbal4_{EPOCHS}ep_20261214"

    q_note_tags = [
        "QUANTILE_NOTE:stats_keys_q01_q99_actually_store_train_only_q02_q98",
        "v3_196ep_1211x137_1214x59",
        "4bucket_sqrt_sampler_0.91x_1.16x",
        f"epochs_{EPOCHS}_steps_{total_steps}",
    ]
    cfg["policy"]["tags"] = q_note_tags
    cfg["job"]["tags"] = q_note_tags

    cfg["steps"] = total_steps
    cfg["eval_steps"] = eval_thresholds[0]
    cfg["save_freq"] = 5000
    cfg["policy"]["scheduler_decay_steps"] = total_rows
    cfg["scheduler"]["num_decay_steps"] = total_rows
    (OUT_DIR / "train_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 2. Build READY.json with full provenance & explicit q02/q98 warning
    ready = {
        "dataset_root": f"{REMOTE_BASE}/dataset",
        "repo_id": REPO_ID,
        "output_dir": f"{REMOTE_BASE}/model",
        "episodes": len(selected),
        "episodes_by_day": {"20261211": 137, "20261214": 59},
        "excluded_ids": excluded,
        "train_episodes": len(train_eps),
        "validation_episodes": len(eval_eps),
        "train_by_day": dict(sorted(tr_day_bal.items())),
        "validation_by_day": dict(sorted(ev_day_bal.items())),
        "train_rows": train_rows,
        "validation_rows": eval_rows,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "steps_per_epoch": steps_per_epoch,
        "steps": total_steps,
        "total_rows_5ep": total_rows,
        "eval_split": EVAL_SPLIT,
        "eval_thresholds_rows": eval_thresholds,
        "train_balance_episodes": dict(sorted(tr_ep_bal.items())),
        "validation_balance_episodes": dict(sorted(ev_ep_bal.items())),
        "train_balance_frames": dict(sorted(tr_frame_bal.items())),
        "bucket_sampler": {
            "enabled": True,
            "strategy": "4_bucket_sqrt_p0.5_seeded_multinomial",
            "power": SAMPLER_POWER,
            "weights": bucket_weights,
            "effective_epoch_pct": effective_pct,
        },
        "validation_indices": sorted(eval_eps),
        "hue": [-0.02, 0.02],
        "normalization_stats": f"exact_train_only_q02_q98_{len(train_eps)}eps_{train_rows}rows",
        "quantile_stats_warning": (
            "IMPORTANT: LeRobot QUANTILES normalizer reads keys named 'q01' and 'q99'. "
            "In V3, those 'q01'/'q99' slots actually store exact train-only 2nd and 98th percentiles (q02/q98) "
            "to keep pan/lift/grip/wrist_flex physical span aligned with V0 (~1.02x) while accommodating V3's "
            "expanded wrist_roll rotations ([-26.6, +63.9] deg) without diluting mid-range gradients."
        ),
        "quantile_percentiles_stored_in_q01_q99_keys": [Q_LO, Q_HI],
        "train_only_action_q02_stored_as_q01": np.round(act_q02, 4).tolist(),
        "train_only_action_q98_stored_as_q99": np.round(act_q98, 4).tolist(),
        "train_only_state_q02_stored_as_q01": np.round(st_q02, 4).tolist(),
        "train_only_state_q98_stored_as_q99": np.round(st_q98, 4).tolist(),
    }
    (OUT_DIR / "READY.json").write_text(json.dumps(ready, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 3. Build launch.sh
    launch_sh = f"""#!/bin/bash
set -uo pipefail
cd {REMOTE_BASE}
test -s READY.json && test -s train_config.json && test -s train.py || {{ echo 'Data not ready'; exit 2; }}
test ! -e model && test ! -e train.pid || {{ echo 'Run output already exists'; exit 3; }}
pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" || exit 4
test -z "$pids" || {{ printf 'GPU in use: %s\\n' "$pids"; exit 4; }}
export HF_HOME=/data/vla_runs/.cache/huggingface HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
umask 077
printf '%s\\n' "$$" > train.pid
/root/miniconda3/envs/smolvla/bin/python -u train.py --config_path="$PWD/train_config.json"
rc=$?
printf '%s\\n' "$rc" > train-exit-code
exit "$rc"
"""
    (OUT_DIR / "launch.sh").write_text(launch_sh, encoding="utf-8")

    # 4. Patch train.py cleanly from v1_trueq_ref/train.py
    src = (REF_DIR / "train.py").read_text(encoding="utf-8")

    # 4a. Inject SeededBucketWeightedSampler helper with gentle sqrt (p=0.5) weighting
    sampler_helper = '''class SeededBucketWeightedSampler(torch.utils.data.Sampler[int]):
    """Deterministic per-epoch weighted sampler using gentle sqrt (p=0.5) 4-bucket balancing."""

    def __init__(self, indices: list[int], weights: list[float], seed: int = 0) -> None:
        assert len(indices) == len(weights) and len(indices) > 0
        self.indices = indices
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.indices)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self.epoch, "seed": self.seed}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.epoch = int(state.get("epoch", 0))

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        drawn = torch.multinomial(self.weights, len(self.indices), replacement=True, generator=g)
        self.epoch += 1
        for pos in drawn.tolist():
            yield self.indices[pos]


def _build_4bucket_balanced_sampler(
    cfg: TrainPipelineConfig,
    dataset: LeRobotDataset,
    drop_n_first_frames: int,
    drop_n_last_frames: int,
    power: float = 0.5,
) -> SeededBucketWeightedSampler:
    import json as _json
    from collections import Counter as _Counter
    from pathlib import Path as _Path

    prov_path = _Path(cfg.dataset.root) / "clean_provenance.json"
    prov = _json.loads(prov_path.read_text(encoding="utf-8"))
    ep_to_bucket = {
        int(e["new_episode_index"]): f"{e['toy']}_{e['layout']}"
        for e in prov["episodes"]
    }
    from_indices = dataset.meta.episodes["dataset_from_index"]
    to_indices = dataset.meta.episodes["dataset_to_index"]
    abs_to_rel = dataset.absolute_to_relative_idx

    indices: list[int] = []
    buckets: list[str] = []
    for ep_idx in dataset.episodes:
        f_idx = int(from_indices[ep_idx])
        t_idx = int(to_indices[ep_idx])
        bname = ep_to_bucket[int(ep_idx)]
        for abs_i in range(f_idx + drop_n_first_frames, t_idx - drop_n_last_frames):
            rel_i = abs_to_rel[abs_i] if abs_to_rel is not None else abs_i
            indices.append(int(rel_i))
            buckets.append(bname)

    counts = _Counter(buckets)
    expected_buckets = {"bear_std", "bear_swap", "snail_std", "snail_swap"}
    assert set(counts.keys()) == expected_buckets, f"Unexpected buckets: {dict(counts)}"
    total = len(indices)
    assert total == len(dataset), f"Sampler length mismatch: {total} != {len(dataset)}"

    raw_w = {k: (1.0 / float(v)) ** power for k, v in counts.items()}
    norm_scale = float(total) / sum(raw_w[k] * float(v) for k, v in counts.items())
    bucket_weight = {k: raw_w[k] * norm_scale for k in counts}
    sample_weights = [bucket_weight[b] for b in buckets]
    mean_w = sum(sample_weights) / float(total)
    assert abs(mean_w - 1.0) < 1e-6, f"Weight mean mismatch: {mean_w}"

    eff_pct = {k: round(100.0 * bucket_weight[k] * counts[k] / float(total), 2) for k in sorted(counts)}
    if is_main_process():
        logging.info(
            "BUCKET_WEIGHTED_SAMPLER_SQRT power=%.2f total=%d frame_counts=%s weights=%s effective_pct=%s",
            power,
            total,
            dict(sorted(counts.items())),
            {k: round(v, 4) for k, v in sorted(bucket_weight.items())},
            eff_pct,
        )
    return SeededBucketWeightedSampler(
        indices=indices,
        weights=sample_weights,
        seed=cfg.seed if cfg.seed is not None else 0,
    )


def make_dataloaders('''

    old_make_dl_sig = "def make_dataloaders("
    assert src.count(old_make_dl_sig) == 1
    src = src.replace(old_make_dl_sig, sampler_helper, 1)

    # 4b. Replace EpisodeAwareSampler with _build_4bucket_balanced_sampler in make_dataloaders
    old_sampler_block = """        sampler = EpisodeAwareSampler(
            dataset.meta.episodes["dataset_from_index"],
            dataset.meta.episodes["dataset_to_index"],
            episode_indices_to_use=dataset.episodes,
            drop_n_first_frames=getattr(active_cfg, "drop_n_first_frames", 0),
            drop_n_last_frames=getattr(active_cfg, "drop_n_last_frames", 0),
            shuffle=True,
            seed=cfg.seed if cfg.seed is not None else 0,
            absolute_to_relative_idx=dataset.absolute_to_relative_idx,
        )"""
    new_sampler_block = """        sampler = _build_4bucket_balanced_sampler(
            cfg,
            dataset,
            drop_n_first_frames=getattr(active_cfg, "drop_n_first_frames", 0),
            drop_n_last_frames=getattr(active_cfg, "drop_n_last_frames", 0),
            power=0.5,
        )"""
    assert src.count(old_sampler_block) == 1
    src = src.replace(old_sampler_block, new_sampler_block, 1)

    # 4c. Replace train-only q01/q99 computation with exact train-only q02/q98 stored into q01/q99 slots + explicit log
    old_stats_block = """    # Recompute exact train-only quantiles/stats for action & observation.state (zero validation leakage, zero aggregate_stats shrinkage)
    if getattr(dataset, "episodes", None) is not None and not cfg.dataset.streaming:
        from pathlib import Path as _Path
        import numpy as _np, pyarrow as _pa, pyarrow.parquet as _pq
        _pfs = sorted((_Path(cfg.dataset.root) / "data").rglob("*.parquet"))
        _tbl = _pa.concat_tables([_pq.read_table(p) for p in _pfs]) if len(_pfs) > 1 else _pq.read_table(_pfs[0])
        _ep_set = set(int(e) for e in dataset.episodes)
        _ep_col = _tbl["episode_index"].to_numpy()
        _mask = _np.isin(_ep_col, list(_ep_set))
        assert int(_mask.sum()) == len(dataset), f"train-only stats row mismatch: {int(_mask.sum())} != {len(dataset)}"
        for _k in ("action", "observation.state"):
            _arr = _np.vstack(_tbl[_k].to_numpy())[_mask].astype(_np.float64)
            _qs = _np.quantile(_arr, [0.01, 0.10, 0.50, 0.90, 0.99], axis=0)
            dataset.meta.stats[_k] = {
                "min": _arr.min(axis=0).astype(_np.float32),
                "max": _arr.max(axis=0).astype(_np.float32),
                "mean": _arr.mean(axis=0).astype(_np.float32),
                "std": _arr.std(axis=0).astype(_np.float32),
                "count": _np.array([len(_arr)], dtype=_np.int64),
                "q01": _qs[0].astype(_np.float32),
                "q10": _qs[1].astype(_np.float32),
                "q50": _qs[2].astype(_np.float32),
                "q90": _qs[3].astype(_np.float32),
                "q99": _qs[4].astype(_np.float32),
            }
        if is_main_process():
            logging.info(
                "TRAIN_ONLY_STATS rows=%d action_q01=%s action_q99=%s state_q01=%s state_q99=%s",
                len(dataset),
                _np.round(dataset.meta.stats["action"]["q01"], 2).tolist(),
                _np.round(dataset.meta.stats["action"]["q99"], 2).tolist(),
                _np.round(dataset.meta.stats["observation.state"]["q01"], 2).tolist(),
                _np.round(dataset.meta.stats["observation.state"]["q99"], 2).tolist(),
            )"""

    new_stats_block = """    # Recompute exact train-only q02/q98 stats for action & observation.state (zero validation leakage).
    # NOTE: Stored under LeRobot QUANTILES keys 'q01'/'q99' because NormalizerProcessorStep reads those key names;
    # the actual percentiles stored are 2nd and 98th (q02/q98), documented in train_config.json tags & READY.json.
    if getattr(dataset, "episodes", None) is not None and not cfg.dataset.streaming:
        from pathlib import Path as _Path
        import numpy as _np, pyarrow as _pa, pyarrow.parquet as _pq
        _pfs = sorted((_Path(cfg.dataset.root) / "data").rglob("*.parquet"))
        _tbl = _pa.concat_tables([_pq.read_table(p) for p in _pfs]) if len(_pfs) > 1 else _pq.read_table(_pfs[0])
        _ep_set = set(int(e) for e in dataset.episodes)
        _ep_col = _tbl["episode_index"].to_numpy()
        _mask = _np.isin(_ep_col, list(_ep_set))
        assert int(_mask.sum()) == len(dataset), f"train-only stats row mismatch: {int(_mask.sum())} != {len(dataset)}"
        for _k in ("action", "observation.state"):
            _arr = _np.vstack(_tbl[_k].to_numpy())[_mask].astype(_np.float64)
            _qs = _np.quantile(_arr, [0.02, 0.10, 0.50, 0.90, 0.98], axis=0)
            dataset.meta.stats[_k] = {
                "min": _arr.min(axis=0).astype(_np.float32),
                "max": _arr.max(axis=0).astype(_np.float32),
                "mean": _arr.mean(axis=0).astype(_np.float32),
                "std": _arr.std(axis=0).astype(_np.float32),
                "count": _np.array([len(_arr)], dtype=_np.int64),
                "q01": _qs[0].astype(_np.float32),
                "q10": _qs[1].astype(_np.float32),
                "q50": _qs[2].astype(_np.float32),
                "q90": _qs[3].astype(_np.float32),
                "q99": _qs[4].astype(_np.float32),
            }
        if is_main_process():
            logging.info(
                "TRAIN_ONLY_STATS_Q02_Q98 (stored_in_q01_q99_keys) rows=%d action_q02=%s action_q98=%s state_q02=%s state_q98=%s",
                len(dataset),
                _np.round(dataset.meta.stats["action"]["q01"], 2).tolist(),
                _np.round(dataset.meta.stats["action"]["q99"], 2).tolist(),
                _np.round(dataset.meta.stats["observation.state"]["q01"], 2).tolist(),
                _np.round(dataset.meta.stats["observation.state"]["q99"], 2).tolist(),
            )"""
    assert src.count(old_stats_block) == 1
    src = src.replace(old_stats_block, new_stats_block, 1)

    # 4d. Update exact step/row constants & assertions
    replacements = [
        (
            "assert (cfg.batch_size, cfg.num_workers, cfg.accelerator.gradient_accumulation.steps, cfg.steps) == (8, 2, 1, 14030)",
            f"assert (cfg.batch_size, cfg.num_workers, cfg.accelerator.gradient_accumulation.steps, cfg.steps) == ({BATCH_SIZE}, 2, 1, {total_steps})",
        ),
        (
            "cfg.steps = 112210",
            f"cfg.steps = {total_rows}",
        ),
        (
            "assert len(train_sampler) == 22442 and parallel_dims.dp_world_size == 1",
            f"assert len(train_sampler) == {train_rows} and parallel_dims.dp_world_size == 1",
        ),
        (
            "is_eval_step = cfg.eval_steps > 0 and any(prev_rows < threshold <= new_rows for threshold in (11221, 22442, 33663, 44884, 56105, 67326, 78547, 89768, 100989, 112210))",
            f"is_eval_step = cfg.eval_steps > 0 and any(prev_rows < threshold <= new_rows for threshold in {tuple(eval_thresholds)})",
        ),
        (
            "def _clock_rows(step):\n    epochs, tail = divmod(step, 2806)\n    return 22442 * epochs + 8 * tail",
            f"def _clock_rows(step):\n    epochs, tail = divmod(step, {steps_per_epoch})\n    return {train_rows} * epochs + {BATCH_SIZE} * tail",
        ),
    ]
    for old, new in replacements:
        assert src.count(old) == 1, f"Replacement target not unique/found: {old}"
        src = src.replace(old, new, 1)

    (OUT_DIR / "train.py").write_text(src, encoding="utf-8")

    # 5. Syntax-check generated train.py & validate JSON files
    compile(src, str(OUT_DIR / "train.py"), "exec")
    json.loads((OUT_DIR / "train_config.json").read_text(encoding="utf-8"))
    json.loads((OUT_DIR / "READY.json").read_text(encoding="utf-8"))
    print(f"Wrote & syntax-checked V3 bundle -> {OUT_DIR}")

    # 6. If built V3 dataset already exists, cross-check exact row counts & quantiles against parquet!
    if (BUILT_DS_DIR / "data").exists() and (BUILT_DS_DIR / "clean_provenance.json").exists():
        import pyarrow as pa
        pfs = sorted((BUILT_DS_DIR / "data").rglob("*.parquet"))
        tbl = pa.concat_tables([pq.read_table(p) for p in pfs]) if len(pfs) > 1 else pq.read_table(pfs[0])
        assert tbl.num_rows == total_frames, f"Built parquet rows {tbl.num_rows} != {total_frames}"
        ep_col = tbl["episode_index"].to_numpy()
        mask = np.isin(ep_col, train_eps)
        assert int(mask.sum()) == train_rows, f"Built train rows {int(mask.sum())} != {train_rows}"
        built_a = np.vstack(tbl["action"].to_numpy())[mask].astype(np.float64)
        built_s = np.vstack(tbl["observation.state"].to_numpy())[mask].astype(np.float64)
        ba_lo, ba_hi = np.quantile(built_a, [Q_LO, Q_HI], axis=0)
        bs_lo, bs_hi = np.quantile(built_s, [Q_LO, Q_HI], axis=0)
        assert np.allclose(ba_lo, act_q02, atol=1e-4) and np.allclose(ba_hi, act_q98, atol=1e-4)
        assert np.allclose(bs_lo, st_q02, atol=1e-4) and np.allclose(bs_hi, st_q98, atol=1e-4)
        print(f"[CROSS-CHECK PASS] Built V3 parquet ({tbl.num_rows}f) matches exact train split ({train_rows}f) & q02/q98!")


if __name__ == "__main__":
    main()
