#!/usr/bin/env python3
"""Build merged & cleaned V3 LeRobot v3.0 dataset from 20261211 (137 eps) + 1214 (59 eps) = 196 eps.

Strictly READ-ONLY on both datasets/20261211 and datasets/1214.
Reuses clean_so101_dataset.py's exact video encoding, metadata finalization, true stats recomputation,
and LeRobotDataset reload verification.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

WORKSPACE = Path(os.environ.get("SO101_WORK_DIR", "."))
sys.path.insert(0, str(WORKSPACE))

from trim_and_audit_episodes import (
    MOTOR_NAMES,
    VIDEO_KEYS,
    _RamVideoBuilder,
    decode_video_slice_rgb,
    finalize_video_metadata,
    read_frame_rgb,
    recompute_true_vector_stats,
    verify_built_dataset,
    write_json_atomic,
)

SRC_11 = WORKSPACE / "datasets" / "20261211"
MAN_11 = WORKSPACE / "datasets" / "20261211_clean_review" / "review_manifest.json"
SRC_14 = WORKSPACE / "datasets" / "1214"
MAN_14 = WORKSPACE / "datasets" / "1214_clean_review" / "review_manifest.json"

OUT_DIR = WORKSPACE / "datasets" / "so101_clean_v3"
REPO_ID = "local/so101_clean_v3"

INC_11 = {f"E{i:03d}" for i in range(108, 122) if i != 113}
EXC_11 = {"E001", "E002", "E003", "E005", "E008", "E113"}
EXC_14 = {"E022"}  # BAD_START(24.9 deg)
# D14_E001 released bear cleanly at f504 and folded back at f515..f657; trim end cleanly at f516.
TRIM_END_OVERRIDE_14 = {"E001": 516}
# Visually verified on frame-0 contact sheet: all 5 eps in batch 162045 are snail_std (snail far/left).
LAYOUT_OVERRIDE_14 = {"E056": "std", "E060": "std"}


def collect_selected_specs() -> tuple[list[dict[str, Any]], list[str]]:
    selected: list[dict[str, Any]] = []
    excluded: list[str] = []

    m11 = json.loads(MAN_11.read_text(encoding="utf-8"))
    for ep in m11["episodes"]:
        eid = ep["id"].upper()
        dec = ep["decision"].lower()
        keep = dec in ("keep", "review")
        if eid in INC_11:
            keep = True
        if eid in EXC_11:
            keep = False
        if keep:
            item = dict(ep)
            item["src_tag"] = "20261211"
            item["src_root"] = str(SRC_11)
            item["global_source_id"] = f"D11_{eid}"
            selected.append(item)
        else:
            excluded.append(f"D11_{eid}")

    m14 = json.loads(MAN_14.read_text(encoding="utf-8"))
    for ep in m14["episodes"]:
        eid = ep["id"].upper()
        if eid in EXC_14:
            excluded.append(f"D14_{eid}")
            continue
        item = dict(ep)
        item["src_tag"] = "20261214"
        item["src_root"] = str(SRC_14)
        item["global_source_id"] = f"D14_{eid}"
        if eid in TRIM_END_OVERRIDE_14:
            item["trim_end"] = TRIM_END_OVERRIDE_14[eid]
            item["trim_len"] = item["trim_end"] - int(item["trim_start"])
        if eid in LAYOUT_OVERRIDE_14:
            item["layout"] = LAYOUT_OVERRIDE_14[eid]
        selected.append(item)

    return selected, excluded


def main() -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    selected, excluded = collect_selected_specs()
    assert len(selected) == 196, f"Expected 196 episodes (137+59), got {len(selected)}"

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    first = selected[0]
    first_vid = Path(first["src_root"]) / first["batch"] / "videos" / VIDEO_KEYS[0] / "chunk-000" / f"file-{first['episode_index']:03d}.mp4"
    h, w, c = read_frame_rgb(first_vid, 0).shape

    features = {
        "action": {"dtype": "float32", "shape": (6,), "names": list(MOTOR_NAMES)},
        "observation.state": {"dtype": "float32", "shape": (6,), "names": list(MOTOR_NAMES)},
        VIDEO_KEYS[0]: {"dtype": "video", "shape": (h, w, c), "names": ["height", "width", "channels"]},
        VIDEO_KEYS[1]: {"dtype": "video", "shape": (h, w, c), "names": ["height", "width", "channels"]},
    }

    print(f"=== BUILDING V3 MERGED CLEAN DATASET -> {OUT_DIR} ===", flush=True)
    print(f"  Selected episodes: {len(selected)} (137 from 20261211 + 59 from 20261214; excluded={excluded})", flush=True)

    batch_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    t_start = time.perf_counter()
    total_written_frames = 0
    provenance_eps: list[dict[str, Any]] = []

    ds = LeRobotDataset.create(
        repo_id=REPO_ID,
        fps=30,
        features=features,
        robot_type="so101_follower",
        root=OUT_DIR,
        use_videos=True,
        batch_encoding_size=999999,
    )

    with _RamVideoBuilder(ds):
        for new_idx, ep in enumerate(selected):
            src_root = Path(ep["src_root"])
            bname = ep["batch"]
            ckey = (str(src_root), bname)
            if ckey not in batch_cache:
                pfs = sorted((src_root / bname / "data").rglob("*.parquet"))
                tbl = pa.concat_tables([pq.read_table(p) for p in pfs]) if len(pfs) > 1 else pq.read_table(pfs[0])
                batch_cache[ckey] = (
                    np.vstack(tbl["observation.state"].to_numpy()).astype(np.float32),
                    np.vstack(tbl["action"].to_numpy()).astype(np.float32),
                    tbl["episode_index"].to_numpy(),
                )
            all_st, all_act, all_ep_idx = batch_cache[ckey]
            ep_mask = all_ep_idx == int(ep["episode_index"])
            st = all_st[ep_mask]
            act = all_act[ep_mask]

            ts = int(ep["trim_start"])
            te = int(ep["trim_end"])
            st_slice = st[ts:te]
            act_slice = act[ts:te]

            side_vid = src_root / bname / "videos" / VIDEO_KEYS[0] / "chunk-000" / f"file-{ep['episode_index']:03d}.mp4"
            eye_vid = src_root / bname / "videos" / VIDEO_KEYS[1] / "chunk-000" / f"file-{ep['episode_index']:03d}.mp4"
            side_frames = decode_video_slice_rgb(side_vid, ts, te)
            eye_frames = decode_video_slice_rgb(eye_vid, ts, te)

            n_slice = len(st_slice)
            assert len(side_frames) == n_slice and len(eye_frames) == n_slice

            task_str = ep["task"]
            for i in range(n_slice):
                ds.add_frame({
                    "observation.state": st_slice[i],
                    "action": act_slice[i],
                    VIDEO_KEYS[0]: side_frames[i],
                    VIDEO_KEYS[1]: eye_frames[i],
                    "task": task_str,
                })
            ds.save_episode()
            total_written_frames += n_slice
            provenance_eps.append({
                "new_episode_index": new_idx,
                "source_id": ep["global_source_id"],
                "source_day": ep["src_tag"],
                "source_batch": bname,
                "source_episode_index": ep["episode_index"],
                "toy": ep["toy"],
                "layout": ep["layout"],
                "orig_len": ep["orig_len"],
                "trim_start": ts,
                "trim_end": te,
                "final_len": n_slice,
                "flags": ep["flags"],
            })
            if (new_idx + 1) % 10 == 0 or (new_idx + 1) == len(selected):
                elapsed = time.perf_counter() - t_start
                print(
                    f"  [{new_idx + 1:3d}/{len(selected)}] frames={total_written_frames} "
                    f"elapsed={elapsed:.1f}s (last={ep['global_source_id']} {n_slice}f)",
                    flush=True,
                )

    finalize_video_metadata(OUT_DIR)
    recompute_true_vector_stats(OUT_DIR)

    balance = {}
    for toy in ("bear", "snail"):
        for lay in ("std", "swap"):
            balance[f"{toy}_{lay}"] = sum(1 for e in provenance_eps if e["toy"] == toy and e["layout"] == lay)
    provenance = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "sources": [str(SRC_11), str(SRC_14)],
        "manifests": [str(MAN_11), str(MAN_14)],
        "repo_id": REPO_ID,
        "total_episodes": len(provenance_eps),
        "total_frames": total_written_frames,
        "by_day": {
            "20261211": sum(1 for e in provenance_eps if e["source_day"] == "20261211"),
            "20261214": sum(1 for e in provenance_eps if e["source_day"] == "20261214"),
        },
        "balance": balance,
        "excluded_ids": excluded,
        "trim_end_overrides_1214": TRIM_END_OVERRIDE_14,
        "episodes": provenance_eps,
    }
    write_json_atomic(OUT_DIR / "clean_provenance.json", provenance)

    verify_built_dataset(OUT_DIR, REPO_ID, len(selected), total_written_frames)
    print(f"[done] V3 clean dataset ready: {OUT_DIR} ({len(selected)} eps, {total_written_frames} frames, balance={balance})", flush=True)


if __name__ == "__main__":
    main()
