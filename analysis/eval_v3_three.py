"""Compare final V3 variants on identical data. Run once per model in the V3 cloud environment."""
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

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("name", choices=["v3","frozen_vlm","temporal12_x2"])
parser.add_argument("--outputs",type=Path,required=True)
parser.add_argument("--out-dir",type=Path,required=True)
parser.add_argument("--v0-name",default="so101_v0_raw")
parser.add_argument("--v2-name",default="so101_v2_clean")
parser.add_argument("--v3-name",default="so101_v3_clean")


TRAIN_PROMPTS = {
    "bear": "Pick up the bear and place it into the box",
    "snail": "Pick up the snail and place it into the box",
}
PARAPHRASE_PROMPTS = {
    "bear": "Place the stuffed animal with black ears into the box",
    "snail": "Grab the green toy and drop it in the blue box",
}
SHORT_PROMPTS = {
    "bear": "pick up the cute panda",
    "snail": "green toy into box",
}


def _reconstruct_v0_train_source_ids(v0_root: Path, v0_repo_id: str = "local/so101_v0_raw") -> set[str]:
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(v0_repo_id, root=v0_root)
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


def _prepare_eval_samples(ds, ep_indices: list[int], stride: int, ep_meta_map: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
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
                "toy": meta_info["toy"],
                "layout": meta_info["layout"],
                "bucket": f"{meta_info['toy']}_{meta_info['layout']}",
                "local_frame": local_i * stride,
                "state": item["observation.state"].float(),
                "side": item["observation.images.side"].float(),
                "eye": item["observation.images.eye_in_hand"].float(),
                "task": item["task"],
                "gt_chunk": item["action"].numpy().astype(np.float64),
                "is_pad": pad,
            })
    return samples


@torch.no_grad()
def _run_predictions(
    policy,
    pre,
    post,
    samples: list[dict[str, Any]],
    task_override: list[str] | None = None,
    batch_size: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    preds = []
    t0 = time.perf_counter()
    for b_start in range(0, len(samples), batch_size):
        chunk = samples[b_start : b_start + batch_size]
        tasks = task_override[b_start : b_start + batch_size] if task_override is not None else [s["task"] for s in chunk]
        batch = {
            "observation.state": torch.stack([s["state"] for s in chunk], dim=0),
            "observation.images.side": torch.stack([s["side"] for s in chunk], dim=0),
            "observation.images.eye_in_hand": torch.stack([s["eye"] for s in chunk], dim=0),
            "task": tasks,
        }
        torch.manual_seed(seed + b_start)
        torch.cuda.manual_seed_all(seed + b_start)
        proc_batch = pre(batch)
        pred_norm = policy.predict_action_chunk(proc_batch)
        outs = [post(pred_norm[:, t_i, :]) for t_i in range(pred_norm.shape[1])]
        preds.append(torch.stack(outs, dim=1).cpu().numpy().astype(np.float64))
    return np.concatenate(preds, axis=0), round(time.perf_counter() - t0, 2)


def _summarize(samples: list[dict[str, Any]], preds: np.ndarray) -> dict[str, Any]:
    gt = np.stack([s["gt_chunk"] for s in samples], axis=0)
    val = np.stack([~s["is_pad"] for s in samples], axis=0)
    abs_e = np.abs(preds - gt)

    local_f = np.array([s["local_frame"] for s in samples])
    states = np.stack([s["state"].numpy().astype(np.float64) for s in samples], axis=0)
    lift = states[:, 1]
    s11_disp = np.max(np.abs(preds[:, 11, :5] - states[:, :5]), axis=1)
    max_gt_wroll12 = np.max(np.abs(gt[:, :12, 4]), axis=1)
    rot_grasp_mask = (lift > -40.0) & ((max_gt_wroll12 >= 20.0) | (np.abs(states[:, 4]) >= 20.0))

    all_mask = np.ones(len(samples), dtype=bool)
    start_mask = local_f < 15
    grasp_mask = lift > -40.0

    def _agg(mask_n: np.ndarray, t_slice: slice) -> dict[str, Any]:
        ae = abs_e[mask_n, t_slice, :]
        vm = val[mask_n, t_slice]
        vm3 = vm[:, :, None]
        denom = max(float(vm.sum()), 1.0)
        pj = (ae * vm3).sum(axis=(0, 1)) / denom
        mae = float((ae * vm3).sum() / (denom * 6.0))
        return {
            "n": int(mask_n.sum()),
            "mae": round(mae, 3),
            "per_joint_mae": {nm: round(float(pj[j]), 3) for j, nm in enumerate(MOTOR_NAMES)},
        }

    buckets = [s["bucket"] for s in samples]
    per_bucket = {}
    for b in sorted(set(buckets)):
        bm = np.array([x == b for x in buckets])
        per_bucket[b] = {
            "exec12": _agg(bm, slice(0, 12)),
            "grasp12": _agg(bm & grasp_mask, slice(0, 12)),
        }

    return {
        "n_samples": len(samples),
        "step0": _agg(all_mask, slice(0, 1)),
        "exec12": _agg(all_mask, slice(0, 12)),
        "chunk50": _agg(all_mask, slice(0, 50)),
        "start_phase_exec12": _agg(start_mask, slice(0, 12)),
        "grasp_phase_exec12": _agg(grasp_mask, slice(0, 12)),
        "rot_grasp_exec12": _agg(rot_grasp_mask, slice(0, 12)),
        "start_disp11_med": round(float(np.median(s11_disp[start_mask])), 2),
        "per_bucket": per_bucket,
    }


def main() -> None:
    import lerobot.policies.pi05  # noqa: F401
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    args = parser.parse_args()
    name = args.name
    v0 = args.outputs / args.v0_name
    v2 = args.outputs / args.v2_name
    v3 = args.outputs / args.v3_name
    V0_DS_ROOT, V2_DS_ROOT, V3_DS_ROOT = [p / "dataset" for p in (v0,v2,v3)]
    run = v3 if name == "v3" else v3.with_name(v3.name+"_"+name)
    V3_CKPT = str(run / "model/checkpoints/024395/pretrained_model")
    args.out_dir.mkdir(parents=True,exist_ok=True)
    OUT_JSON = args.out_dir / (name+".json")

    # Reconstruct exact strictly 3-way unseen 10 episodes (586 frames)
    v2_ready = json.loads((v2 / "READY.json").read_text())
    v3_ready = json.loads((v3 / "READY.json").read_text())
    v2_prov = json.loads((V2_DS_ROOT / "clean_provenance.json").read_text())
    v3_prov = json.loads((V3_DS_ROOT / "clean_provenance.json").read_text())

    v0_train_src = _reconstruct_v0_train_source_ids(V0_DS_ROOT, f"local/{args.v0_name}")
    v2_ev_idx = set(v2_ready["validation_indices"])
    v2_train_src = {f"D11_{e['source_id']}" for i, e in enumerate(v2_prov["episodes"]) if i not in v2_ev_idx}
    v3_ev_idx = sorted(int(i) for i in v3_ready["validation_indices"])
    v3_ep_map = {int(e["new_episode_index"]): e for e in v3_prov["episodes"]}
    v3_ev_eps = [v3_ep_map[i] for i in v3_ev_idx]

    set_3way_all10 = {
        e["source_id"]
        for e in v3_ev_eps
        if e["source_id"] not in v0_train_src and e["source_id"] not in v2_train_src
    }
    idx_3way = [i for i in v3_ev_idx if v3_ep_map[i]["source_id"] in set_3way_all10]
    print(f"[setup] 3-way strictly unseen episodes ({len(idx_3way)}): {sorted(set_3way_all10)}", flush=True)

    # Load V3 (024395)
    ds0_meta = LeRobotDatasetMetadata(f"local/{args.v0_name}", root=V0_DS_ROOT)
    cfg = PreTrainedConfig.from_pretrained(V3_CKPT)
    cfg.pretrained_path = V3_CKPT
    cfg.use_peft = True
    cfg.device = "cuda"
    policy = make_policy(cfg, ds_meta=ds0_meta)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=V3_CKPT,
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )

    orig_lora_b = [key for key, _ in policy.named_parameters() if "lora_B" in key]

    delta_ts = {"action": [i / 30.0 for i in range(50)]}
    ds_v3 = LeRobotDataset(
        f"local/{args.v3_name}",
        root=V3_DS_ROOT,
        episodes=idx_3way,
        delta_timestamps=delta_ts,
        video_backend="pyav",
    )
    samples = _prepare_eval_samples(ds_v3, idx_3way, stride=4, ep_meta_map=v3_ep_map)
    print(f"[samples] Prepared {len(samples)} frames", flush=True)

    if len(idx_3way) != 10 or len(samples) != 586:
        raise ValueError("Unexpected evaluation set")
    print("LoRA layers",len(orig_lora_b))
    if len(orig_lora_b) != (92 if name == "frozen_vlm" else 128):
        raise ValueError("Unexpected LoRA module count")
    pr, _ = _run_predictions(policy, pre, post, samples, batch_size=8, seed=42)
    assert np.isfinite(pr).all()
    summ = _summarize(samples, pr)
    print(name,summ["exec12"])
    summ["per_episode"] = {}
    for sid in sorted(set_3way_all10):
        inds = [i for i,x in enumerate(samples) if x["source_id"] == sid]
        metrics = _summarize([samples[i] for i in inds], pr[inds])
        summ["per_episode"][sid] = metrics["exec12"]["mae"]
    gt=np.stack([x["gt_chunk"] for x in samples])
    valid=np.stack([~x["is_pad"] for x in samples])
    summ["all_valid_steps"]=int(valid.sum())
    starts=[i for i,x in enumerate(samples) if x["local_frame"]<15]
    st=np.stack([samples[i]["state"].numpy()[:5] for i in starts])
    summ["gt_disp11_med"]=round(float(np.median(abs(gt[starts,11,:5]-st).max(axis=1))),3)
    summ["start_disp11_mae"]=round(float(abs(abs(gt[starts,11,:5]-st).max(axis=1)-abs(pr[starts,11,:5]-st).max(axis=1)).mean()),3)
    # --- Bonus: 48-frame Language-Conditioning & Zero-Shot Paraphrase Probe ---
    # Pick 12 evenly spaced frames per bucket (covering start + approach + grasp!)
    probe_samples: list[dict[str, Any]] = []
    for b in sorted({s["bucket"] for s in samples}):
        bs = [s for s in samples if s["bucket"] == b]
        idxs = np.linspace(0, len(bs) - 1, min(12, len(bs)), dtype=int)
        probe_samples.extend([bs[i] for i in idxs])

    gt_probe = np.stack([s["gt_chunk"] for s in probe_samples], axis=0)
    val_probe = np.stack([~s["is_pad"] for s in probe_samples], axis=0)[:, :12, None]
    denom_p = max(float(val_probe.sum() * 6.0), 1.0)

    p_true = [TRAIN_PROMPTS[s["toy"]] for s in probe_samples]
    p_opp = [TRAIN_PROMPTS["snail" if s["toy"] == "bear" else "bear"] for s in probe_samples]
    p_para = [PARAPHRASE_PROMPTS[s["toy"]] for s in probe_samples]
    p_short = [SHORT_PROMPTS[s["toy"]] for s in probe_samples]

    if len(probe_samples)!=48: raise ValueError()
    pr_true, _ = _run_predictions(policy, pre, post, probe_samples, p_true, batch_size=8, seed=777)
    pr_opp, _ = _run_predictions(policy, pre, post, probe_samples, p_opp, batch_size=8, seed=777)
    pr_para, _ = _run_predictions(policy, pre, post, probe_samples, p_para, batch_size=8, seed=777)
    pr_short, _ = _run_predictions(policy, pre, post, probe_samples, p_short, batch_size=8, seed=777)

    def _mae12(pr_arr: np.ndarray) -> float:
        return round(float((np.abs(pr_arr[:, :12, :] - gt_probe[:, :12, :]) * val_probe).sum() / denom_p), 3)

    def _sep(a: np.ndarray, b: np.ndarray) -> float:
        return round(float(np.abs(a[:, :12, :] - b[:, :12, :]).mean()), 3)

    def _pan_sep(a: np.ndarray, b: np.ndarray) -> float:
        return round(float(np.abs(a[:, :50, 0] - b[:, :50, 0]).mean()), 3)

    # Does paraphrase stay closer to true prompt than to opposite prompt?
    d_para_true = np.abs(pr_para[:, :50, :] - pr_true[:, :50, :]).mean(axis=(1, 2))
    d_para_opp = np.abs(pr_para[:, :50, :] - pr_opp[:, :50, :]).mean(axis=(1, 2))
    d_short_true = np.abs(pr_short[:, :50, :] - pr_true[:, :50, :]).mean(axis=(1, 2))
    d_short_opp = np.abs(pr_short[:, :50, :] - pr_opp[:, :50, :]).mean(axis=(1, 2))

    language = {
        "train_true_exec12_mae": _mae12(pr_true),
        "train_opp_exec12_mae": _mae12(pr_opp),
        "paraphrase_exec12_mae": _mae12(pr_para),
        "short_prompt_exec12_mae": _mae12(pr_short),
        "train_vs_opp_exec12_sep_deg": _sep(pr_true, pr_opp),
        "train_vs_opp_pan50_sep_deg": _pan_sep(pr_true, pr_opp),
        "paraphrase_vs_true_exec12_diff_deg": _sep(pr_para, pr_true),
        "short_vs_true_exec12_diff_deg": _sep(pr_short, pr_true),
        "paraphrase_closer_to_true_pct": round(float(100.0 * np.mean(d_para_true < d_para_opp)), 1),
        "short_closer_to_true_pct": round(float(100.0 * np.mean(d_short_true < d_short_opp)), 1),
    }
    print(f"[LANG:{name:11s}] {json.dumps(language)}", flush=True)

    payload=dict(model=name,metrics=summ,language=language,probe=[(x["source_id"],x["local_frame"]) for x in probe_samples],ids=sorted(set_3way_all10))
    OUT_JSON.write_text(json.dumps(payload,indent=2))
    print("DONE",name)

if __name__ == "__main__":
    main()
