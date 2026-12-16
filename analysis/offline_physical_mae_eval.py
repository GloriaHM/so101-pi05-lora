#!/usr/bin/env python3
"""Offline open-loop physical-degree comparison of V0, V2, and V3 checkpoints on strictly unseen episodes.

Runs on 智星云 GPU using single-base multi-adapter PEFT loading (identical base weights,
each model uses its own saved preprocessor/postprocessor normalizer stats).
Computes unnormalized joint-angle error in physical degrees so models with different
quantile spans are compared strictly apples-to-apples, with zero train/eval leakage.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

MOTOR_NAMES = ["pan", "lift", "elbow", "w_flex", "w_roll", "grip"]
DEFAULT_SLOTS = {
    "v0": "/data/vla_runs/outputs/so101_raw_v0/model/checkpoints/021505/pretrained_model",
    "v2": "/data/vla_runs/outputs/so101_clean_v2/model/checkpoints/019206/pretrained_model",
    "v3_ep30": "/data/vla_runs/outputs/so101_clean_v3/model/checkpoints/014377/pretrained_model",
    "v3_ep35": "/data/vla_runs/outputs/so101_clean_v3/model/checkpoints/016878/pretrained_model",
    "v3_ep50": "/data/vla_runs/outputs/so101_clean_v3/model/checkpoints/024395/pretrained_model",
}


def _reconstruct_v0_train_source_ids(v0_root: Path) -> set[str]:
    """Reconstruct V0's exact training episode source IDs (D11_E001..D11_E143) directly from V0 dataset meta."""
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata("local/so101_raw_v0", root=v0_root)
    ep_tasks = meta.episodes["tasks"]
    task_to_eps: dict[str, list[int]] = {}
    for ep_idx in range(meta.total_episodes):
        tk = ep_tasks[ep_idx][0] if ep_tasks[ep_idx] else ""
        task_to_eps.setdefault(tk, []).append(ep_idx)

    v0_eval_idx: set[int] = set()
    for eps in task_to_eps.values():
        n_ev = min(math.ceil(len(eps) * 0.11), len(eps) - 1)
        step = len(eps) / n_ev
        ev_set = {int(k * step) for k in range(n_ev)}
        i = 0
        while len(ev_set) < n_ev and i < len(eps):
            ev_set.add(i)
            i += 1
        v0_eval_idx.update(eps[j] for j in ev_set)

    return {f"D11_E{idx + 1:03d}" for idx in range(meta.total_episodes) if idx not in v0_eval_idx}


def _load_adapters(slot_ckpts: dict[str, str], v0_ds_root: Path, *, dataset_id="local/so101_raw_v0"):
    import lerobot.policies.pi05  # noqa: F401
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from peft import PeftModel

    slot_names = list(slot_ckpts.keys())
    first_slot = slot_names[0]
    first_ckpt = str(Path(slot_ckpts[first_slot]).resolve())

    print(f"[load] Loading base + first adapter '{first_slot}' from {first_ckpt}", flush=True)
    ds0_meta = LeRobotDatasetMetadata(dataset_id, root=v0_ds_root)
    cfg0 = PreTrainedConfig.from_pretrained(first_ckpt)
    cfg0.pretrained_path = first_ckpt
    cfg0.use_peft = True
    cfg0.device = "cuda"

    policy = make_policy(cfg0, ds_meta=ds0_meta)
    assert isinstance(policy, PeftModel), f"Expected PeftModel, got {type(policy)}"
    policy.eval()

    adapter_names: dict[str, str] = {first_slot: "default"}
    pre_procs: dict[str, Any] = {}
    post_procs: dict[str, Any] = {}

    for slot in slot_names:
        ckpt = str(Path(slot_ckpts[slot]).resolve())
        if slot != first_slot:
            print(f"[load] Attaching adapter '{slot}' from {ckpt}", flush=True)
            policy.load_adapter(ckpt, adapter_name=slot, is_trainable=False)
            adapter_names[slot] = slot
        cfg_i = PreTrainedConfig.from_pretrained(ckpt)
        cfg_i.pretrained_path = ckpt
        cfg_i.device = "cuda"
        pre, post = make_pre_post_processors(
            policy_cfg=cfg_i,
            pretrained_path=ckpt,
            preprocessor_overrides={"device_processor": {"device": "cuda"}},
        )
        pre_procs[slot] = pre
        post_procs[slot] = post

    return policy, adapter_names, pre_procs, post_procs


def _prepare_eval_samples(
    ds,
    ep_indices: list[int],
    stride: int,
    ep_meta_map: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    from_idx_arr = ds.meta.episodes["dataset_from_index"]
    to_idx_arr = ds.meta.episodes["dataset_to_index"]
    for ep_idx in ep_indices:
        f0 = int(from_idx_arr[ep_idx])
        f1 = int(to_idx_arr[ep_idx])
        meta_info = ep_meta_map[ep_idx]
        for local_i, abs_i in enumerate(range(f0, f1, stride)):
            rel_i = ds.absolute_to_relative_idx[abs_i] if ds.absolute_to_relative_idx is not None else abs_i
            item = ds[int(rel_i)]
            pad = item["action_is_pad"].numpy().astype(bool)
            samples.append({
                "ep_idx": ep_idx,
                "source_id": meta_info["source_id"],
                "source_day": meta_info["source_day"],
                "bucket": f"{meta_info['toy']}_{meta_info['layout']}",
                "local_frame": local_i * stride,
                "state": item["observation.state"].float(),
                "side": item["observation.images.side"].float(),
                "eye": item["observation.images.eye_in_hand"].float(),
                "task": item["task"],
                "gt_chunk": item["action"].numpy().astype(np.float64),  # (50, 6)
                "is_pad": pad,  # (50,)
            })
    return samples


@torch.no_grad()
def _run_model_predictions(
    policy,
    adapter_name: str,
    pre,
    post,
    samples: list[dict[str, Any]],
    batch_size: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Run deterministic inference for one adapter on a list of samples; returns (N, 50, 6) physical degrees."""
    policy.set_adapter(adapter_name)
    preds = []
    t0 = time.perf_counter()
    for b_start in range(0, len(samples), batch_size):
        chunk = samples[b_start : b_start + batch_size]
        batch = {
            "observation.state": torch.stack([s["state"] for s in chunk], dim=0),
            "observation.images.side": torch.stack([s["side"] for s in chunk], dim=0),
            "observation.images.eye_in_hand": torch.stack([s["eye"] for s in chunk], dim=0),
            "task": [s["task"] for s in chunk],
        }
        # Deterministic RNG per sample index so every model sees identical flow-matching noise per sample
        torch.manual_seed(seed + b_start)
        torch.cuda.manual_seed_all(seed + b_start)

        proc_batch = pre(batch)
        pred_norm = policy.predict_action_chunk(proc_batch)  # (B, 50, 6)
        outs = [post(pred_norm[:, t_i, :]) for t_i in range(pred_norm.shape[1])]
        pred_flat = torch.stack(outs, dim=1).cpu().numpy().astype(np.float64)
        preds.append(pred_flat)
    elapsed = time.perf_counter() - t0
    return np.concatenate(preds, axis=0), round(elapsed, 2)


def _summarize_subset(
    samples: list[dict[str, Any]],
    preds: np.ndarray,
    allowed_source_ids: set[str],
) -> dict[str, Any]:
    keep_idx = [i for i, s in enumerate(samples) if s["source_id"] in allowed_source_ids]
    sub_s = [samples[i] for i in keep_idx]
    sub_p = preds[keep_idx]  # (N, 50, 6)

    gt = np.stack([s["gt_chunk"] for s in sub_s], axis=0)
    val = np.stack([~s["is_pad"] for s in sub_s], axis=0)
    err = sub_p - gt
    abs_e = np.abs(err)
    sq_e = err ** 2

    local_f = np.array([s["local_frame"] for s in sub_s])
    states = np.stack([s["state"].numpy().astype(np.float64) for s in sub_s], axis=0)
    lift = states[:, 1]
    s0_disp = np.max(np.abs(sub_p[:, 0, :5] - states[:, :5]), axis=1)
    s11_disp = np.max(np.abs(sub_p[:, 11, :5] - states[:, :5]), axis=1)
    # Rotated-grasp frames: during grasp (lift > -40) where target or current wrist_roll is substantially rotated (>= 20 deg)
    max_gt_wroll12 = np.max(np.abs(gt[:, :12, 4]), axis=1)
    rot_grasp_mask = (lift > -40.0) & ((max_gt_wroll12 >= 20.0) | (np.abs(states[:, 4]) >= 20.0))

    all_mask = np.ones(len(sub_s), dtype=bool)
    start_mask = local_f < 15
    grasp_mask = lift > -40.0

    def _agg(mask_n: np.ndarray, t_slice: slice) -> dict[str, Any]:
        if not np.any(mask_n):
            return {"n": 0}
        ae = abs_e[mask_n, t_slice, :]
        se = sq_e[mask_n, t_slice, :]
        vm = val[mask_n, t_slice]
        vm3 = vm[:, :, None]
        denom = max(float(vm.sum()), 1.0)
        per_joint_mae = (ae * vm3).sum(axis=(0, 1)) / denom
        mae = float((ae * vm3).sum() / (denom * 6.0))
        rmse = float(np.sqrt((se * vm3).sum() / (denom * 6.0)))
        return {
            "n": int(mask_n.sum()),
            "mae": round(mae, 3),
            "rmse": round(rmse, 3),
            "per_joint_mae": {nm: round(float(per_joint_mae[j]), 3) for j, nm in enumerate(MOTOR_NAMES)},
        }

    buckets = [s["bucket"] for s in sub_s]
    sids = [s["source_id"] for s in sub_s]

    per_bucket = {}
    for b in sorted(set(buckets)):
        bm = np.array([x == b for x in buckets])
        per_bucket[b] = {
            "exec12": _agg(bm, slice(0, 12)),
            "grasp12": _agg(bm & grasp_mask, slice(0, 12)),
            "chunk50": _agg(bm, slice(0, 50)),
        }

    per_ep = {}
    for eid in sorted(set(sids)):
        em = np.array([x == eid for x in sids])
        per_ep[eid] = {
            "bucket": next(s["bucket"] for s in sub_s if s["source_id"] == eid),
            "exec12_mae": _agg(em, slice(0, 12))["mae"],
            "grasp12_mae": _agg(em & grasp_mask, slice(0, 12)).get("mae"),
            "chunk50_mae": _agg(em, slice(0, 50))["mae"],
            "wroll_grasp12_mae": _agg(em & grasp_mask, slice(0, 12)).get("per_joint_mae", {}).get("w_roll"),
            "start_disp11_med": round(float(np.median(s11_disp[em & start_mask])), 2) if np.any(em & start_mask) else None,
        }

    return {
        "n_episodes": len(set(sids)),
        "n_samples": len(sub_s),
        "step0": _agg(all_mask, slice(0, 1)),
        "exec12": _agg(all_mask, slice(0, 12)),
        "chunk50": _agg(all_mask, slice(0, 50)),
        "start_phase_exec12": _agg(start_mask, slice(0, 12)),
        "grasp_phase_exec12": _agg(grasp_mask, slice(0, 12)),
        "rot_grasp_exec12": _agg(rot_grasp_mask, slice(0, 12)),
        "start_disp0_med": round(float(np.median(s0_disp[start_mask])), 2) if np.any(start_mask) else None,
        "start_disp11_med": round(float(np.median(s11_disp[start_mask])), 2) if np.any(start_mask) else None,
        "per_bucket": per_bucket,
        "per_ep": per_ep,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out-json", default="/data/vla_runs/outputs/so101_clean_v3/offline_eval_v0_v2_v3.json")
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    v0_ds_root = Path("/data/vla_runs/outputs/so101_raw_v0/dataset")
    v2_ds_root = Path("/data/vla_runs/outputs/so101_clean_v2/dataset")
    v3_ds_root = Path("/data/vla_runs/outputs/so101_clean_v3/dataset")

    v2_ready = json.loads(Path("/data/vla_runs/outputs/so101_clean_v2/READY.json").read_text())
    v3_ready = json.loads(Path("/data/vla_runs/outputs/so101_clean_v3/READY.json").read_text())
    v2_prov = json.loads((v2_ds_root / "clean_provenance.json").read_text())
    v3_prov = json.loads((v3_ds_root / "clean_provenance.json").read_text())

    v0_train_src = _reconstruct_v0_train_source_ids(v0_ds_root)
    v2_ev_idx = set(v2_ready["validation_indices"])
    v2_train_src = {f"D11_{e['source_id']}" for i, e in enumerate(v2_prov["episodes"]) if i not in v2_ev_idx}
    v3_ev_idx = sorted(int(i) for i in v3_ready["validation_indices"])
    v3_ev_idx_set = set(v3_ev_idx)
    v3_train_src = {e["source_id"] for i, e in enumerate(v3_prov["episodes"]) if i not in v3_ev_idx_set}

    v3_ep_map = {int(e["new_episode_index"]): e for e in v3_prov["episodes"]}
    v3_ev_eps = [v3_ep_map[i] for i in v3_ev_idx]

    # Strict zero-leakage episode sets
    set_3way_1211 = {e["source_id"] for e in v3_ev_eps if e["source_day"] == "20261211" and e["source_id"] not in v0_train_src and e["source_id"] not in v2_train_src}
    set_3way_1214 = {e["source_id"] for e in v3_ev_eps if e["source_day"] == "20261214" and e["source_id"] not in v0_train_src and e["source_id"] not in v2_train_src}
    set_3way_all10 = set_3way_1211 | set_3way_1214
    set_v2v3_all12 = {e["source_id"] for e in v3_ev_eps if e["source_id"] not in v2_train_src}
    set_v3_all22 = {e["source_id"] for e in v3_ev_eps}

    # Hard leakage assertions
    for sid in set_3way_all10:
        assert sid not in v0_train_src and sid not in v2_train_src and sid not in v3_train_src, f"Leakage: {sid}"
    for sid in set_v2v3_all12:
        assert sid not in v2_train_src and sid not in v3_train_src, f"Leakage: {sid}"
    for sid in set_v3_all22:
        assert sid not in v3_train_src, f"Leakage: {sid}"

    print(f"[leak-check] 3-way unseen 12/11 ({len(set_3way_1211)}): {sorted(set_3way_1211)}", flush=True)
    print(f"[leak-check] 3-way unseen 12/14 ({len(set_3way_1214)}): {sorted(set_3way_1214)}", flush=True)
    print(f"[leak-check] 3-way unseen ALL   ({len(set_3way_all10)}): {sorted(set_3way_all10)}", flush=True)
    print(f"[leak-check] V2+V3 unseen ALL   ({len(set_v2v3_all12)}): {sorted(set_v2v3_all12)}", flush=True)
    print(f"[leak-check] V3 full eval       ({len(set_v3_all22)}): {sorted(set_v3_all22)}", flush=True)

    policy, adapter_names, pre_procs, post_procs = _load_adapters(DEFAULT_SLOTS, v0_ds_root)

    delta_ts = {"action": [i / 30.0 for i in range(50)]}
    ds_v3 = LeRobotDataset(
        "local/so101_clean_v3",
        root=v3_ds_root,
        episodes=v3_ev_idx,
        delta_timestamps=delta_ts,
        video_backend="pyav",
    )

    # Order episodes so 3-way unseen 10 eps come first, then extra 2 V2+V3 eps, then remaining 10 V3-only eps.
    # That way batch_start indices for the first 10 eps are identical across all 5 models!
    idx_3way = [i for i in v3_ev_idx if v3_ep_map[i]["source_id"] in set_3way_all10]
    idx_v2_extra = [i for i in v3_ev_idx if v3_ep_map[i]["source_id"] in (set_v2v3_all12 - set_3way_all10)]
    idx_v3_only = [i for i in v3_ev_idx if v3_ep_map[i]["source_id"] in (set_v3_all22 - set_v2v3_all12)]

    samples_3way = _prepare_eval_samples(ds_v3, idx_3way, args.stride, v3_ep_map)
    samples_v2_extra = _prepare_eval_samples(ds_v3, idx_v2_extra, args.stride, v3_ep_map)
    samples_v3_only = _prepare_eval_samples(ds_v3, idx_v3_only, args.stride, v3_ep_map)

    samples_v2_all = samples_3way + samples_v2_extra
    samples_v3_all = samples_v2_all + samples_v3_only
    print(
        f"[samples] 3-way(10ep)={len(samples_3way)}, v2+v3(12ep)={len(samples_v2_all)}, v3_full(22ep)={len(samples_v3_all)}",
        flush=True,
    )

    preds_by_slot: dict[str, tuple[list[dict[str, Any]], np.ndarray, float]] = {}
    for slot in DEFAULT_SLOTS:
        parts_s = [samples_3way]
        parts_p = []
        total_dt = 0.0
        pr1, dt1 = _run_model_predictions(
            policy, adapter_names[slot], pre_procs[slot], post_procs[slot], samples_3way, args.batch_size, seed=42
        )
        parts_p.append(pr1)
        total_dt += dt1

        if slot != "v0":
            pr2, dt2 = _run_model_predictions(
                policy, adapter_names[slot], pre_procs[slot], post_procs[slot], samples_v2_extra, args.batch_size, seed=10042
            )
            parts_s.append(samples_v2_extra)
            parts_p.append(pr2)
            total_dt += dt2

        if slot.startswith("v3_"):
            pr3, dt3 = _run_model_predictions(
                policy, adapter_names[slot], pre_procs[slot], post_procs[slot], samples_v3_only, args.batch_size, seed=20042
            )
            parts_s.append(samples_v3_only)
            parts_p.append(pr3)
            total_dt += dt3

        target_samples = [x for seg in parts_s for x in seg]
        pr = np.concatenate(parts_p, axis=0)
        dt = round(total_dt, 2)
        preds_by_slot[slot] = (target_samples, pr, dt)
        s_all10 = _summarize_subset(target_samples, pr, set_3way_all10)
        s_1214 = _summarize_subset(target_samples, pr, set_3way_1214)
        print(
            f"[done:{slot:7s}] {len(target_samples):4d} samples ({dt:5.1f}s) | "
            f"10ep_exec12={s_all10['exec12']['mae']:.3f} grasp12={s_all10['grasp_phase_exec12']['mae']:.3f} "
            f"rot12={s_all10['rot_grasp_exec12']['mae']:.3f} | "
            f"1214_6ep_exec12={s_1214['exec12']['mae']:.3f} wroll_g12={s_1214['grasp_phase_exec12']['per_joint_mae']['w_roll']:.3f}",
            flush=True,
        )

    out_payload = {
        "slot_ckpts": DEFAULT_SLOTS,
        "stride": args.stride,
        "episode_sets": {
            "strict_3way_1211_4ep": sorted(set_3way_1211),
            "strict_3way_1214_6ep": sorted(set_3way_1214),
            "strict_3way_all_10ep": sorted(set_3way_all10),
            "strict_v2v3_all_12ep": sorted(set_v2v3_all12),
            "strict_v3_full_22ep": sorted(set_v3_all22),
        },
        "timings_s": {slot: preds_by_slot[slot][2] for slot in DEFAULT_SLOTS},
        "bench_3way_all10": {
            slot: _summarize_subset(preds_by_slot[slot][0], preds_by_slot[slot][1], set_3way_all10)
            for slot in DEFAULT_SLOTS
        },
        "bench_3way_1211_4ep": {
            slot: _summarize_subset(preds_by_slot[slot][0], preds_by_slot[slot][1], set_3way_1211)
            for slot in DEFAULT_SLOTS
        },
        "bench_3way_1214_6ep": {
            slot: _summarize_subset(preds_by_slot[slot][0], preds_by_slot[slot][1], set_3way_1214)
            for slot in DEFAULT_SLOTS
        },
        "bench_v2v3_12ep": {
            slot: _summarize_subset(preds_by_slot[slot][0], preds_by_slot[slot][1], set_v2v3_all12)
            for slot in ["v2", "v3_ep30", "v3_ep35", "v3_ep50"]
        },
        "bench_v3_full_22ep": {
            slot: _summarize_subset(preds_by_slot[slot][0], preds_by_slot[slot][1], set_v3_all22)
            for slot in ["v3_ep30", "v3_ep35", "v3_ep50"]
        },
    }
    out_path = Path(args.out_json)
    out_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
