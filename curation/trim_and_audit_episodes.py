#!/usr/bin/env python3
"""Read-only audit, keyframe contact-sheet review, and clean/merge builder for SO-101 LeRobot v3.0 datasets.

Strictly read-only on --src-dir: never modifies or deletes any source files.

Typical workflow:
  1. Audit & generate anomaly keyframe contact sheets + review_manifest.json:
     python clean_so101_dataset.py --audit \
       --src-dir ${WORK_DIR:-.}/datasets/20261211 \
       --review-dir ${WORK_DIR:-.}/datasets/20261211_clean_review

  2. Visually inspect anomaly_contact_sheet_*.png (takes ~3 minutes), optionally edit
     decisions in review_manifest.json (or pass --include / --exclude / --include-review).

  3. Build a brand-new merged & trimmed LeRobot v3.0 dataset ready for pi0.5 training:
     python clean_so101_dataset.py --build \
       --src-dir ${WORK_DIR:-.}/datasets/20261211 \
       --review-dir ${WORK_DIR:-.}/datasets/20261211_clean_review \
       --out-dir ${WORK_DIR:-.}/datasets/so101_user_clean_20261211_v1
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

av.logging.set_level(av.logging.ERROR)

MOTOR_NAMES = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
VIDEO_KEYS = ("observation.images.side", "observation.images.eye_in_hand")
FOLDED_REF = np.array([1.1, -98.6, 98.6, 54.5, 3.4, 0.8], dtype=np.float64)

# Default reference ROI on the side camera (640x480) for static background alignment & box interior check.
BG_ROI = (0, 200, 180, 640)        # y0, y1, x0, x1 (upper wall/bed/headboard, away from moving arm)
BOX_ROI = (120, 260, 260, 520)     # y0, y1, x0, x1 (blue box interior)
SETTLE_ROI = (100, 440, 180, 630)  # y0, y1, x0, x1 (box + drop zone + right desk for visual settle check)
OUTSIDE_RIGHT_ROI = (240, 460, 500, 640)  # y0, y1, x0, x1 (right desk outside box to catch rolled-out toys)


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def discover_unique_batches(src_dir: Path) -> tuple[list[Path], list[dict[str, str]]]:
    """Find LeRobot v3.0 batch directories under src_dir, skipping duplicate unrecovered dirs."""
    all_dirs = sorted(
        d for d in src_dir.iterdir()
        if d.is_dir() and (d / "meta" / "info.json").is_file() and (d / "data").is_dir()
    )
    dir_names = {d.name for d in all_dirs}
    unique: list[Path] = []
    skipped: list[dict[str, str]] = []
    for d in all_dirs:
        if f"{d.name}_recovered" in dir_names:
            skipped.append({"batch": d.name, "reason": f"duplicate of {d.name}_recovered"})
            continue
        unique.append(d)
    return unique, skipped


def read_frame_rgb(video_path: Path, frame_idx: int) -> np.ndarray:
    """Read a single RGB uint8 frame from mp4 via OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idx = max(0, min(int(frame_idx), max(0, total - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Failed to read frame {idx} from {video_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def decode_video_slice_rgb(video_path: Path, start: int, end: int) -> list[np.ndarray]:
    """Decode exact frame slice [start:end] as RGB uint8 numpy arrays using PyAV (single-threaded, deadlock-free)."""
    frames: list[np.ndarray] = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        for idx, frame in enumerate(container.decode(stream)):
            if idx < start:
                continue
            if idx >= end:
                break
            frames.append(frame.to_ndarray(format="rgb24"))
    expected = end - start
    if len(frames) != expected:
        raise RuntimeError(f"Video slice length mismatch for {video_path}[{start}:{end}]: got {len(frames)}, expected {expected}")
    return frames


def compute_camera_shift(ref_rgb: np.ndarray, rgb: np.ndarray) -> tuple[float, float, float, float]:
    """Return (dx, dy, phase_resp, edge_cos) comparing background/box framing against reference."""
    y0, y1, x0, x1 = BG_ROI
    g_ref = cv2.cvtColor(ref_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_cur = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    (dx, dy), resp = cv2.phaseCorrelate(g_ref, g_cur)

    def _edge_vec(img: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(img[40:300, 240:620], cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (9, 9), 2.0).ravel()
        return mag / (float(np.linalg.norm(mag)) + 1e-6)

    edge_cos = float(np.dot(_edge_vec(ref_rgb), _edge_vec(rgb)))
    return float(dx), float(dy), float(resp), edge_cos


def find_visual_settle_frame(
    video_path: Path,
    start_check: int,
    n_frames: int,
    *,
    px_thresh: float = 15.0,
    min_moving_px: int = 60,
) -> int:
    """Scan side-view drop/box ROI from start_check to end to find the last frame where the toy is still moving."""
    if n_frames <= 1:
        return max(0, n_frames - 1)
    y0, y1, x0, x1 = SETTLE_ROI
    scan_from = max(0, int(start_check) - 5)
    cap = cv2.VideoCapture(str(video_path))
    last_motion = int(start_check)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, scan_from)
        prev1: np.ndarray | None = None
        prev2: np.ndarray | None = None
        for fi in range(scan_from, n_frames):
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            roi = cv2.GaussianBlur(bgr[y0:y1, x0:x1], (5, 5), 0).astype(np.float32)
            moved = False
            if prev1 is not None:
                d1 = np.abs(roi - prev1).mean(axis=2)
                if int((d1 > px_thresh).sum()) >= min_moving_px:
                    moved = True
            if not moved and prev2 is not None:
                d2 = np.abs(roi - prev2).mean(axis=2)
                if int((d2 > px_thresh).sum()) >= min_moving_px:
                    moved = True
            if moved:
                last_motion = fi
            prev2 = prev1
            prev1 = roi
    finally:
        cap.release()
    return last_motion


def compute_trim_window(
    states: np.ndarray,
    actions: np.ndarray,
    *,
    keep_prefix: int = 8,
    keep_suffix: int = 15,
    visual_settle_frame: int | None = None,
) -> tuple[int, int, int, int]:
    """Compute (trim_start, trim_end, first_move, last_active) using joint motion + optional visual settle."""
    n = len(states)
    if n <= 1:
        return 0, n, 0, max(0, n - 1)

    state_disp = np.max(np.abs(states - states[0]), axis=1)
    act_lead = np.max(np.abs(actions - states), axis=1)
    moved_mask = (states[:, 1] > -95.0) | (states[:, 2] < 93.0) | (state_disp > 3.0) | (act_lead > 5.0)
    moved_idx = np.where(moved_mask)[0]
    first_move = int(moved_idx[0]) if len(moved_idx) > 0 else 0

    state_vel = np.max(np.abs(np.diff(states, axis=0)), axis=1)
    act_vel = np.max(np.abs(np.diff(actions, axis=0)), axis=1)
    active_idx = np.where((state_vel > 0.6) | (act_vel > 0.6))[0]
    last_active = int(active_idx[-1]) + 1 if len(active_idx) > 0 else n - 1

    settle_ref = max(last_active, int(visual_settle_frame)) if visual_settle_frame is not None else last_active
    trim_start = max(0, first_move - int(keep_prefix))
    trim_end = min(n, settle_ref + 1 + int(keep_suffix))
    if trim_end <= trim_start:
        trim_start, trim_end = 0, n
    return trim_start, trim_end, first_move, last_active


def detect_layout(toy: str, states: np.ndarray, rgb_start: np.ndarray | None = None) -> str:
    """Detect 'std' vs 'swap' from frame-0 green snail desk position (y<285=far/std, y>=285=near/swap), fallback to pan."""
    if rgb_start is not None and rgb_start.shape[0] >= 460 and rgb_start.shape[1] >= 400:
        roi = rgb_start[170:460, 80:400]
        r = roi[:, :, 0].astype(np.int16)
        g = roi[:, :, 1].astype(np.int16)
        b = roi[:, :, 2].astype(np.int16)
        gmask = (g - np.maximum(r, b)) > 22
        ys = np.where(gmask)[0] + 170
        if len(ys) >= 50:
            cy = float(np.median(ys))
            return "std" if cy < 285.0 else "swap"

    mask = (states[:, 1] > -25.0) & (states[:, 5] > 18.0)
    if not np.any(mask):
        return "unknown"
    pan_med = float(np.median(states[mask, 0]))
    if toy == "bear":
        return "std" if pan_med > 2.0 else "swap"
    return "std" if pan_med < 2.0 else "swap"


def audit_dataset(
    src_dir: Path,
    review_dir: Path,
    *,
    keep_prefix: int = 8,
    keep_suffix: int = 15,
    ref_batch_hint: str | None = None,
) -> dict[str, Any]:
    """Audit all unique batches under src_dir, write review_manifest.json and anomaly contact sheets."""
    src_dir = src_dir.expanduser().resolve()
    review_dir = review_dir.expanduser().resolve()
    if review_dir == src_dir or src_dir in review_dir.parents:
        raise ValueError(f"--review-dir ({review_dir}) must not be inside --src-dir ({src_dir})")
    review_dir.mkdir(parents=True, exist_ok=True)

    batches, skipped_batches = discover_unique_batches(src_dir)
    if not batches:
        raise RuntimeError(f"No valid LeRobot v3.0 batch directories found under {src_dir}")

    # Pick reference batch for side camera alignment (latest batch by default, matching current camera setup).
    ref_batch = batches[-1]
    if ref_batch_hint:
        matched = [b for b in batches if ref_batch_hint in b.name]
        if matched:
            ref_batch = matched[-1]
    ref_vid = ref_batch / "videos" / VIDEO_KEYS[0] / "chunk-000" / "file-000.mp4"
    ref_rgb = read_frame_rgb(ref_vid, 0)

    episodes: list[dict[str, Any]] = []
    ep_counter = 0

    for batch_dir in batches:
        tasks_t = pq.read_table(batch_dir / "meta" / "tasks.parquet")
        task_str = tasks_t["__index_level_0__"][0].as_py()
        toy = "bear" if "bear" in task_str.lower() else "snail"
        has_pending_marker = (batch_dir / ".pending_h264").exists()

        first_side_vid = batch_dir / "videos" / VIDEO_KEYS[0] / "chunk-000" / "file-000.mp4"
        first_rgb = read_frame_rgb(first_side_vid, 0)
        dx, dy, resp, edge_cos = compute_camera_shift(ref_rgb, first_rgb)

        cam_flag: str | None = None
        if edge_cos < 0.45:
            if abs(dy) > 15.0 or abs(dx) > 30.0 or resp < 0.08:
                cam_flag = "CAM_HEAVY_SHIFT"
            else:
                cam_flag = "CAM_MOD_SHIFT"

        data_files = sorted((batch_dir / "data").rglob("*.parquet"))
        tables = [pq.read_table(pf) for pf in data_files]
        full_tbl = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
        all_states = np.vstack(full_tbl["observation.state"].to_numpy()).astype(np.float64)
        all_actions = np.vstack(full_tbl["action"].to_numpy()).astype(np.float64)
        all_eps = full_tbl["episode_index"].to_numpy()

        for ep_idx in [int(x) for x in np.unique(all_eps)]:
            ep_counter += 1
            ep_id = f"E{ep_counter:03d}"
            mask = all_eps == ep_idx
            s = all_states[mask]
            a = all_actions[mask]
            n = len(s)

            side_vid = batch_dir / "videos" / VIDEO_KEYS[0] / "chunk-000" / f"file-{ep_idx:03d}.mp4"
            eye_vid = batch_dir / "videos" / VIDEO_KEYS[1] / "chunk-000" / f"file-{ep_idx:03d}.mp4"
            if not side_vid.is_file() or not eye_vid.is_file():
                raise FileNotFoundError(f"Missing video for {batch_dir.name} ep{ep_idx}")

            rgb_start = read_frame_rgb(side_vid, 0)
            rgb_end = read_frame_rgb(side_vid, n - 1)

            _, _, first_move_raw, last_active_raw = compute_trim_window(
                s, a, keep_prefix=keep_prefix, keep_suffix=keep_suffix
            )
            last_visual_settle = find_visual_settle_frame(side_vid, last_active_raw, n)
            trim_s, trim_e, first_move, last_active = compute_trim_window(
                s, a, keep_prefix=keep_prefix, keep_suffix=keep_suffix, visual_settle_frame=last_visual_settle
            )
            trim_len = trim_e - trim_s
            layout = detect_layout(toy, s, rgb_start=rgb_start)

            # Kinematic diagnostics
            flags: list[str] = []
            hard_drop_flags: list[str] = []

            if cam_flag == "CAM_HEAVY_SHIFT":
                flags.append(cam_flag)
                hard_drop_flags.append(cam_flag)
            elif cam_flag == "CAM_MOD_SHIFT":
                flags.append(cam_flag)

            if not (np.isfinite(s).all() and np.isfinite(a).all()):
                flags.append("NAN_INF")
                hard_drop_flags.append("NAN_INF")

            init_diff = float(np.max(np.abs(s[0] - FOLDED_REF)))
            if init_diff > 15.0:
                flags.append(f"BAD_START({init_diff:.1f})")

            g = s[:, 5]
            closes = np.where((g[:-1] >= 20.0) & (g[1:] < 20.0) & (s[:-1, 1] > -30.0))[0]
            distinct_closes: list[int] = []
            for c in closes:
                if not distinct_closes or int(c) - distinct_closes[-1] > 25:
                    distinct_closes.append(int(c))
            if len(distinct_closes) == 0:
                flags.append("NO_CLOSE")
                hard_drop_flags.append("NO_CLOSE")
            elif len(distinct_closes) >= 2:
                flags.append(f"REGRASP({len(distinct_closes)})")

            end_grip_peak = float(np.max(g[-20:])) if n >= 20 else float(g[-1])
            end_grip = float(g[-1])
            if end_grip_peak < 20.0:
                flags.append(f"NO_RELEASE(end_g={end_grip:.1f})")
                if end_grip < 15.0:
                    hard_drop_flags.append("NO_RELEASE")
            elif end_grip < 15.0:
                flags.append(f"RECLOSED_END(end_g={end_grip:.1f})")
                hard_drop_flags.append("RECLOSED_END")

            if n > 400:
                flags.append(f"LONG({n})")
                if n > 600:
                    hard_drop_flags.append("EXTREME_LONG")
            if trim_len < 80:
                flags.append(f"SHORT_TRIM({trim_len})")
                hard_drop_flags.append("SHORT_TRIM")

            # Visual box-occupancy check on start vs final frame
            by0, by1, bx0, bx1 = BOX_ROI
            roi0 = rgb_start[by0:by1, bx0:bx1]
            roi1 = rgb_end[by0:by1, bx0:bx1]
            box_px = int((np.abs(roi1.astype(np.float32) - roi0.astype(np.float32)).mean(axis=2) > 25.0).sum())
            r1, g1, b1 = roi1[:, :, 0].astype(np.int16), roi1[:, :, 1].astype(np.int16), roi1[:, :, 2].astype(np.int16)
            green_in_box = int(((g1 - np.maximum(r1, b1)) > 18).sum())
            dark_in_box = int(((r1 < 65) & (g1 < 65) & (b1 < 65)).sum())

            ry0, ry1, rx0, rx1 = OUTSIDE_RIGHT_ROI
            outside_right_px = int(
                (np.abs(rgb_end[ry0:ry1, rx0:rx1].astype(np.float32) - rgb_start[ry0:ry1, rx0:rx1].astype(np.float32)).mean(axis=2) > 30.0).sum()
            )

            if box_px < 1200:
                flags.append(f"EMPTY_BOX({box_px}px)")
                hard_drop_flags.append("EMPTY_BOX")
            elif outside_right_px > 1200 and toy == "bear" and dark_in_box < 800:
                flags.append(f"ROLLED_OUT_RIGHT({outside_right_px}px)")
                hard_drop_flags.append("ROLLED_OUT_RIGHT")
            elif toy == "snail" and green_in_box < 300:
                flags.append(f"LOW_GREEN_BOX({green_in_box}px)")
            elif toy == "bear" and dark_in_box < 100:
                flags.append(f"LOW_DARK_BOX({dark_in_box}px)")
            elif toy == "bear" and green_in_box > 450:
                flags.append(f"GREEN_IN_BOX_ROI({green_in_box}px)")

            # Keyframe indices for contact sheet: trimmed start, grasp close, release peak, trimmed end
            grasp_f = distinct_closes[0] if distinct_closes else (trim_s + trim_e) // 2
            after_grasp = g[grasp_f:trim_e]
            rel_f = grasp_f + int(np.argmax(after_grasp)) if len(after_grasp) > 0 else max(trim_s, trim_e - 10)
            key_frames = [trim_s, min(max(grasp_f, trim_s), trim_e - 1), min(max(rel_f, trim_s), trim_e - 1), trim_e - 1]

            if hard_drop_flags:
                decision = "drop"
            elif flags:
                decision = "review"
            else:
                decision = "keep"

            episodes.append({
                "id": ep_id,
                "decision": decision,
                "batch": batch_dir.name,
                "episode_index": ep_idx,
                "toy": toy,
                "task": task_str,
                "layout": layout,
                "orig_len": n,
                "first_move": first_move,
                "last_active": last_active,
                "last_visual_settle": last_visual_settle,
                "trim_start": trim_s,
                "trim_end": trim_e,
                "trim_len": trim_len,
                "flags": flags,
                "hard_drop_flags": hard_drop_flags,
                "has_pending_marker": has_pending_marker,
                "metrics": {
                    "init_diff": round(init_diff, 2),
                    "end_grip": round(end_grip, 2),
                    "n_closes": len(distinct_closes),
                    "max_wrist_roll": round(float(np.max(s[:, 4])), 1),
                    "box_px": box_px,
                    "green_in_box": green_in_box,
                    "dark_in_box": dark_in_box,
                    "cam_edge_cos": round(edge_cos, 3),
                    "cam_dx": round(dx, 1),
                    "cam_dy": round(dy, 1),
                },
                "key_frames": key_frames,
            })

    # Render contact sheets for all 'drop' and 'review' episodes
    to_inspect = [e for e in episodes if e["decision"] in ("drop", "review")]
    sheet_paths = render_contact_sheets(src_dir, review_dir, to_inspect)

    # Summary statistics
    counts = {k: sum(1 for e in episodes if e["decision"] == k) for k in ("keep", "review", "drop")}
    orig_frames_all = sum(e["orig_len"] for e in episodes)
    keep_orig_frames = sum(e["orig_len"] for e in episodes if e["decision"] == "keep")
    keep_trim_frames = sum(e["trim_len"] for e in episodes if e["decision"] == "keep")
    balance_keep = {}
    for toy in ("bear", "snail"):
        for lay in ("std", "swap"):
            balance_keep[f"{toy}_{lay}"] = sum(
                1 for e in episodes if e["decision"] == "keep" and e["toy"] == toy and e["layout"] == lay
            )

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "src_dir": str(src_dir),
        "ref_batch": ref_batch.name,
        "keep_prefix_frames": keep_prefix,
        "keep_suffix_frames": keep_suffix,
        "skipped_duplicate_batches": skipped_batches,
        "summary": {
            "total_unique_episodes": len(episodes),
            "decision_counts": counts,
            "orig_frames_all_unique": orig_frames_all,
            "keep_orig_frames": keep_orig_frames,
            "keep_trim_frames": keep_trim_frames,
            "keep_balance": balance_keep,
            "contact_sheets": [str(p) for p in sheet_paths],
        },
        "episodes": episodes,
    }
    manifest_path = review_dir / "review_manifest.json"
    write_json_atomic(manifest_path, manifest)

    print(f"=== AUDIT COMPLETE (READ-ONLY on {src_dir}) ===")
    print(f"  Unique batches: {len(batches)} (skipped duplicates: {len(skipped_batches)})")
    print(f"  Total unique episodes: {len(episodes)}  ->  keep={counts['keep']}, review={counts['review']}, drop={counts['drop']}")
    print(f"  Keep-only balance: {balance_keep}")
    print(f"  Frames (keep-only): {keep_orig_frames} -> {keep_trim_frames} after trim ({100.0 * (1 - keep_trim_frames / max(1, keep_orig_frames)):.1f}% idle trimmed)")
    print(f"  Manifest: {manifest_path}")
    for sp in sheet_paths:
        print(f"  Contact sheet: {sp}")
    print("\n--- EPISODES NEEDING REVIEW OR RECOMMENDED DROP ---")
    for e in to_inspect:
        short = e["batch"].replace("so101_", "").replace("_pilot_no_relative_limit_", "_")
        print(
            f"  [{e['id']}] {e['decision'].upper():6s} | {short:30s} ep{e['episode_index']} "
            f"({e['toy']}/{e['layout']:4s}) {e['orig_len']:4d}->{e['trim_len']:3d}f | {' '.join(e['flags'])}"
        )
    return manifest


def render_contact_sheets(
    src_dir: Path,
    review_dir: Path,
    episodes: list[dict[str, Any]],
    *,
    rows_per_sheet: int = 12,
    tile_w: int = 240,
    tile_h: int = 180,
) -> list[Path]:
    """Render high-clarity 4-keyframe contact sheet PNGs for flagged episodes."""
    if not episodes:
        return []

    # Sort: drops first, then reviews
    ordered = sorted(episodes, key=lambda e: (0 if e["decision"] == "drop" else 1, e["id"]))
    hdr_h = 28
    col_labels = ("1.Start(trim)", "2.Grasp", "3.Release", "4.End(trim)")
    sheet_w = tile_w * 4
    paths: list[Path] = []

    for sheet_idx in range(0, len(ordered), rows_per_sheet):
        chunk = ordered[sheet_idx : sheet_idx + rows_per_sheet]
        sheet_h = len(chunk) * (hdr_h + tile_h)
        canvas = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)

        for r_i, ep in enumerate(chunk):
            y_top = r_i * (hdr_h + tile_h)
            bg = (135, 32, 32) if ep["decision"] == "drop" else (140, 92, 18)
            draw.rectangle([0, y_top, sheet_w, y_top + hdr_h], fill=bg)
            short = ep["batch"].replace("so101_", "").replace("_pilot_no_relative_limit_", "_")
            header = (
                f"[{ep['id']}] {ep['decision'].upper()} | {short} ep{ep['episode_index']} "
                f"| {ep['toy']}/{ep['layout']} | {ep['orig_len']}->{ep['trim_len']}f "
                f"(trim {ep['trim_start']}:{ep['trim_end']}) | {' '.join(ep['flags'])}"
            )
            draw.text((8, y_top + 7), header, fill=(255, 255, 255))

            side_vid = src_dir / ep["batch"] / "videos" / VIDEO_KEYS[0] / "chunk-000" / f"file-{ep['episode_index']:03d}.mp4"
            for c_i, f_idx in enumerate(ep["key_frames"]):
                rgb = read_frame_rgb(side_vid, f_idx)
                tile = Image.fromarray(rgb).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
                x0 = c_i * tile_w
                canvas.paste(tile, (x0, y_top + hdr_h))
                # Corner timestamp tag
                tag = f"{col_labels[c_i]} f{f_idx} ({f_idx / 30.0:.1f}s)"
                draw.rectangle([x0, y_top + hdr_h, x0 + 165, y_top + hdr_h + 16], fill=(0, 0, 0))
                draw.text((x0 + 4, y_top + hdr_h + 2), tag, fill=(245, 245, 245))

        out_p = review_dir / f"anomaly_contact_sheet_{len(paths) + 1}.png"
        canvas.save(out_p)
        paths.append(out_p)
    return paths


class _RamVideoBuilder:
    """In-RAM video encoder + float64 image stats hook for LeRobotDataset (zero temp PNGs, no uint8 std bug)."""

    def __init__(self, dataset: Any):
        self.dataset = dataset
        self.ram: dict[str, np.ndarray] = {}
        self.old: Any = None

    def __enter__(self) -> "_RamVideoBuilder":
        from lerobot.datasets import compute_stats as stats

        d = self.dataset
        self.old = (d._save_image, d.save_episode, d.clear_episode_buffer, stats.sample_images)
        d._save_image = self.save_image
        d.save_episode = self.save
        d.clear_episode_buffer = self.clear
        stats.sample_images = self.sample_images
        return self

    def __exit__(self, *exc: Any) -> bool:
        from lerobot.datasets import compute_stats as stats

        d = self.dataset
        d._save_image, d.save_episode, d.clear_episode_buffer, stats.sample_images = self.old
        self.ram.clear()
        d.finalize()
        return False

    def save_image(self, img: Any, path: Any, compress_level: int = 1) -> None:
        arr = np.asarray(img)
        if arr.ndim != 3 or arr.shape[-1] != 3 or arr.dtype != np.uint8:
            raise ValueError(f"Unexpected RGB frame: {arr.shape} {arr.dtype}")
        self.ram[str(path)] = arr

    def sample_images(self, names: list[str]) -> np.ndarray:
        from lerobot.datasets import compute_stats as stats

        return np.stack([
            stats.auto_downsample_height_width(self.ram[names[i]].transpose(2, 0, 1)).astype(np.float64)
            for i in stats.sample_indices(len(names))
        ])

    def clear(self, delete_images: bool = True) -> Any:
        self.ram.clear()
        return self.old[2](delete_images=delete_images)

    def _encode_key(self, out_path: Path, frame_names: list[str], fps: int) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        temp = out_path.with_suffix(".part.mp4")
        h, w, _ = self.ram[frame_names[0]].shape
        with av.open(str(temp), "w", format="mp4") as container:
            stream = container.add_stream(
                "h264", int(fps), options={"preset": "veryfast", "crf": "23", "g": "2"}
            )
            stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
            stream.codec_context.thread_count = 4
            for name in frame_names:
                frame = av.VideoFrame.from_ndarray(self.ram[name], format="rgb24")
                for pkt in stream.encode(frame):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)
        os.replace(temp, out_path)

    def save(self) -> Any:
        d = self.dataset
        b = d.episode_buffer
        if not b["size"]:
            raise RuntimeError("Empty episode buffer")
        info = d.meta.info
        ep = int(b["episode_index"])
        chunk, file_idx = divmod(ep, int(info["chunks_size"]))
        for key in VIDEO_KEYS:
            self._encode_key(
                d.root / info["video_path"].format(video_key=key, chunk_index=chunk, file_index=file_idx),
                list(b[key]),
                d.fps,
            )
        return self.old[1]()


def finalize_video_metadata(out_dir: Path) -> None:
    """Populate videos/*/chunk_index, file_index, from/to_timestamp in episodes parquet and video info in info.json."""
    from lerobot.datasets.video_utils import get_video_info

    ip = out_dir / "meta" / "info.json"
    info = json.loads(ip.read_text(encoding="utf-8"))
    fps = float(info["fps"])
    chunks_size = int(info["chunks_size"])

    ep_files = [(p, pq.read_table(p)) for p in sorted((out_dir / "meta" / "episodes").rglob("*.parquet"))]
    rows = sorted([row for _, t in ep_files for row in t.to_pylist()], key=lambda r: int(r["episode_index"]))
    if [int(r["episode_index"]) for r in rows] != list(range(int(info["total_episodes"]))):
        raise RuntimeError("Episode index mismatch during finalize_video_metadata")

    offsets: dict[int, dict[str, Any]] = {}
    sample_paths: dict[str, Path] = {}
    for row in rows:
        ep = int(row["episode_index"])
        n = int(row["length"])
        chunk, file_idx = divmod(ep, chunks_size)
        fields: dict[str, Any] = {}
        for key in VIDEO_KEYS:
            vp = out_dir / info["video_path"].format(video_key=key, chunk_index=chunk, file_index=file_idx)
            if not vp.is_file():
                raise FileNotFoundError(f"Expected encoded video missing: {vp}")
            sample_paths.setdefault(key, vp)
            stem = "videos/" + key
            fields[stem + "/chunk_index"] = chunk
            fields[stem + "/file_index"] = file_idx
            fields[stem + "/from_timestamp"] = 0.0
            fields[stem + "/to_timestamp"] = n / fps
        offsets[ep] = fields

    for p, table in ep_files:
        ids = [int(i) for i in table["episode_index"].to_pylist()]
        for col_name in offsets[ids[0]]:
            arr_type = pa.float64() if col_name.endswith("timestamp") else pa.int64()
            values = pa.array([offsets[i][col_name] for i in ids], type=arr_type)
            col_idx = table.schema.get_field_index(col_name)
            table = table.set_column(col_idx, col_name, values) if col_idx >= 0 else table.append_column(col_name, values)
        tmp = p.with_suffix(".tmp")
        pq.write_table(table, tmp)
        os.replace(tmp, p)

    for key, vp in sample_paths.items():
        info["features"][key]["info"] = get_video_info(vp)
    write_json_atomic(ip, info)


def recompute_true_vector_stats(out_dir: Path) -> dict[str, Any]:
    """Recompute exact global quantiles/min/max/mean/std from full parquet data.

    Works around LeRobot 0.4.3 aggregate_stats() averaging single-episode q01/q99 values,
    which severely shrinks multi-layout joint ranges and saturates pi0.5 discretized state tokens.
    """
    sp = out_dir / "meta" / "stats.json"
    stats_data = json.loads(sp.read_text(encoding="utf-8"))
    pfs = sorted((out_dir / "data").rglob("*.parquet"))
    if not pfs:
        raise FileNotFoundError(f"No parquet files found under {out_dir / 'data'}")
    tbl = pa.concat_tables([pq.read_table(p) for p in pfs]) if len(pfs) > 1 else pq.read_table(pfs[0])
    n = len(tbl)

    scalar_keys = ("timestamp", "frame_index", "episode_index", "index", "task_index")
    vector_keys = ("action", "observation.state")

    for key in vector_keys:
        if key not in tbl.column_names:
            continue
        arr = np.vstack(tbl[key].to_numpy()).astype(np.float64)
        qs = np.quantile(arr, [0.01, 0.10, 0.50, 0.90, 0.99], axis=0)
        stats_data[key] = {
            "min": arr.min(axis=0).tolist(),
            "max": arr.max(axis=0).tolist(),
            "mean": arr.mean(axis=0).tolist(),
            "std": arr.std(axis=0).tolist(),
            "count": [int(n)],
            "q01": qs[0].tolist(),
            "q10": qs[1].tolist(),
            "q50": qs[2].tolist(),
            "q90": qs[3].tolist(),
            "q99": qs[4].tolist(),
        }

    for key in scalar_keys:
        if key not in tbl.column_names:
            continue
        arr = tbl[key].to_numpy().astype(np.float64).reshape(-1, 1)
        qs = np.quantile(arr, [0.01, 0.10, 0.50, 0.90, 0.99], axis=0)
        is_int = key in ("frame_index", "episode_index", "index", "task_index")
        stats_data[key] = {
            "min": [int(arr.min())] if is_int else arr.min(axis=0).tolist(),
            "max": [int(arr.max())] if is_int else arr.max(axis=0).tolist(),
            "mean": arr.mean(axis=0).tolist(),
            "std": arr.std(axis=0).tolist(),
            "count": [int(n)],
            "q01": qs[0].tolist(),
            "q10": qs[1].tolist(),
            "q50": qs[2].tolist(),
            "q90": qs[3].tolist(),
            "q99": qs[4].tolist(),
        }

    write_json_atomic(sp, stats_data)
    return stats_data


def verify_built_dataset(out_dir: Path, repo_id: str, expected_eps: int, expected_frames: int) -> None:
    """Strictly reload with LeRobotDataset and check frames, shapes, tasks, true quantiles, and image stats."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id, root=out_dir, video_backend="pyav")
    assert ds.num_episodes == expected_eps, f"num_episodes mismatch: {ds.num_episodes} != {expected_eps}"
    assert len(ds) == expected_frames, f"total_frames mismatch: {len(ds)} != {expected_frames}"

    saved_stats = json.loads((out_dir / "meta" / "stats.json").read_text(encoding="utf-8"))
    for key in VIDEO_KEYS:
        stds = [ch[0][0] for ch in saved_stats[key]["std"]]
        assert all(s > 0.05 for s in stds), f"Image std looks corrupted/zero for {key}: {stds}"

    pfs = sorted((out_dir / "data").rglob("*.parquet"))
    tbl = pa.concat_tables([pq.read_table(p) for p in pfs]) if len(pfs) > 1 else pq.read_table(pfs[0])
    for key in ("action", "observation.state"):
        arr = np.vstack(tbl[key].to_numpy()).astype(np.float64)
        q01, q99 = np.quantile(arr, [0.01, 0.99], axis=0)
        assert np.allclose(saved_stats[key]["q01"], q01, atol=1e-3), f"{key} q01 mismatch vs global parquet"
        assert np.allclose(saved_stats[key]["q99"], q99, atol=1e-3), f"{key} q99 mismatch vs global parquet"

    sample_idxs = sorted({0, expected_frames // 3, (2 * expected_frames) // 3, expected_frames - 1})
    for idx in sample_idxs:
        item = ds[idx]
        assert tuple(item["action"].shape) == (6,), f"Bad action shape at {idx}: {item['action'].shape}"
        assert tuple(item["observation.state"].shape) == (6,), f"Bad state shape at {idx}"
        for key in VIDEO_KEYS:
            assert item[key].ndim == 3 and item[key].shape[0] == 3, f"Bad {key} shape at {idx}: {item[key].shape}"
            assert np.isfinite(item[key].numpy()).all(), f"Non-finite pixels at {idx}"

    print(
        f"[verify] PASS: LeRobotDataset reload ok (episodes={ds.num_episodes}, "
        f"frames={len(ds)}, tasks={ds.meta.total_tasks}, sample_checks={len(sample_idxs)})"
    )


def parse_id_set(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {tok.strip().upper() for tok in raw.split(",") if tok.strip()}


def build_clean_dataset(
    src_dir: Path,
    review_dir: Path,
    out_dir: Path,
    *,
    repo_id: str,
    include_review: bool = False,
    include_ids: set[str] | None = None,
    exclude_ids: set[str] | None = None,
    no_trim: bool = False,
    overwrite: bool = False,
) -> Path:
    """Build a brand-new merged & trimmed LeRobot v3.0 dataset from review_manifest.json (read-only on src_dir)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    src_dir = src_dir.expanduser().resolve()
    review_dir = review_dir.expanduser().resolve()
    out_dir = out_dir.expanduser().resolve()
    if out_dir == src_dir or src_dir in out_dir.parents:
        raise ValueError(f"--out-dir ({out_dir}) must NEVER equal or be inside --src-dir ({src_dir})")
    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {out_dir} (pass --overwrite to replace)")
        shutil.rmtree(out_dir)

    manifest_path = review_dir / "review_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}. Run --audit first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    inc = include_ids or set()
    exc = exclude_ids or set()
    selected: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for ep in manifest["episodes"]:
        eid = ep["id"].upper()
        dec = ep["decision"].lower()
        keep = dec == "keep" or (include_review and dec == "review")
        if eid in inc:
            keep = True
        if eid in exc:
            keep = False
        (selected if keep else dropped).append(ep)

    if not selected:
        raise RuntimeError("No episodes selected for build!")

    # Read reference shape from first selected video
    first_vid = src_dir / selected[0]["batch"] / "videos" / VIDEO_KEYS[0] / "chunk-000" / f"file-{selected[0]['episode_index']:03d}.mp4"
    sample_rgb = read_frame_rgb(first_vid, 0)
    h, w, c = sample_rgb.shape

    features = {
        "action": {"dtype": "float32", "shape": (6,), "names": list(MOTOR_NAMES)},
        "observation.state": {"dtype": "float32", "shape": (6,), "names": list(MOTOR_NAMES)},
        VIDEO_KEYS[0]: {"dtype": "video", "shape": (h, w, c), "names": ["height", "width", "channels"]},
        VIDEO_KEYS[1]: {"dtype": "video", "shape": (h, w, c), "names": ["height", "width", "channels"]},
    }

    print(f"=== BUILDING CLEAN DATASET -> {out_dir} ===")
    print(f"  Selected episodes: {len(selected)} (excluded: {len(dropped)}, no_trim={no_trim})")

    # Cache batch parquet arrays so each batch file is read once
    batch_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    t_start = time.perf_counter()
    total_written_frames = 0
    provenance_eps: list[dict[str, Any]] = []

    ds = LeRobotDataset.create(
        repo_id=repo_id,
        fps=30,
        features=features,
        robot_type="so101_follower",
        root=out_dir,
        use_videos=True,
        batch_encoding_size=999999,
    )

    with _RamVideoBuilder(ds):
        for new_idx, ep in enumerate(selected):
            bname = ep["batch"]
            if bname not in batch_cache:
                pfs = sorted((src_dir / bname / "data").rglob("*.parquet"))
                tbl = pa.concat_tables([pq.read_table(p) for p in pfs]) if len(pfs) > 1 else pq.read_table(pfs[0])
                batch_cache[bname] = (
                    np.vstack(tbl["observation.state"].to_numpy()).astype(np.float32),
                    np.vstack(tbl["action"].to_numpy()).astype(np.float32),
                    tbl["episode_index"].to_numpy(),
                )
            all_st, all_act, all_ep_idx = batch_cache[bname]
            ep_mask = all_ep_idx == int(ep["episode_index"])
            st = all_st[ep_mask]
            act = all_act[ep_mask]

            ts = 0 if no_trim else int(ep["trim_start"])
            te = len(st) if no_trim else int(ep["trim_end"])
            st_slice = st[ts:te]
            act_slice = act[ts:te]

            side_vid = src_dir / bname / "videos" / VIDEO_KEYS[0] / "chunk-000" / f"file-{ep['episode_index']:03d}.mp4"
            eye_vid = src_dir / bname / "videos" / VIDEO_KEYS[1] / "chunk-000" / f"file-{ep['episode_index']:03d}.mp4"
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
                "source_id": ep["id"],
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
            if (new_idx + 1) % 5 == 0 or (new_idx + 1) == len(selected):
                elapsed = time.perf_counter() - t_start
                print(
                    f"  [{new_idx + 1:3d}/{len(selected)}] frames={total_written_frames} "
                    f"elapsed={elapsed:.1f}s (last={ep['id']} {n_slice}f)",
                    flush=True,
                )

    finalize_video_metadata(out_dir)
    recompute_true_vector_stats(out_dir)

    balance = {}
    for toy in ("bear", "snail"):
        for lay in ("std", "swap"):
            balance[f"{toy}_{lay}"] = sum(1 for e in provenance_eps if e["toy"] == toy and e["layout"] == lay)
    provenance = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "src_dir": str(src_dir),
        "manifest": str(manifest_path),
        "repo_id": repo_id,
        "no_trim": no_trim,
        "include_review": include_review,
        "include_ids": sorted(inc),
        "exclude_ids": sorted(exc),
        "total_episodes": len(provenance_eps),
        "total_frames": total_written_frames,
        "balance": balance,
        "excluded_ids": [e["id"] for e in dropped],
        "episodes": provenance_eps,
    }
    write_json_atomic(out_dir / "clean_provenance.json", provenance)

    verify_built_dataset(out_dir, repo_id, len(selected), total_written_frames)
    print(f"[done] Clean dataset ready: {out_dir} ({len(selected)} eps, {total_written_frames} frames, balance={balance})")
    return out_dir


def run_self_test() -> int:
    """Offline synthetic test covering trim, audit, contact sheet, build, and LeRobotDataset reload."""
    from tempfile import TemporaryDirectory
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    with TemporaryDirectory(prefix="so101-clean-test-") as tmp:
        root = Path(tmp)
        src = root / "src"
        review = root / "review"
        out = root / "out"

        # Create 2 tiny synthetic v3.0 source batches (bear + snail) with idle prefixes
        for bname, task_str, pan_sign in [
            ("so101_bear_pilot_no_relative_limit_20261211_191629", "Pick up the bear and place it into the box", 1.0),
            ("so101_snail_pilot_no_relative_limit_20261211_191246", "Pick up the snail and place it into the box", -1.0),
        ]:
            bdir = src / bname
            features = {
                "action": {"dtype": "float32", "shape": (6,), "names": list(MOTOR_NAMES)},
                "observation.state": {"dtype": "float32", "shape": (6,), "names": list(MOTOR_NAMES)},
                VIDEO_KEYS[0]: {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]},
                VIDEO_KEYS[1]: {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]},
            }
            d = LeRobotDataset.create("local/synth", 30, features, robot_type="so101_follower", root=bdir, use_videos=True, batch_encoding_size=999999)
            with _RamVideoBuilder(d):
                # 140 frames: 30 idle folded prefix + 85 active + 25 idle suffix
                n = 140
                for t in range(n):
                    st = FOLDED_REF.copy().astype(np.float32)
                    if t >= 30:
                        prog = min(1.0, (t - 30) / 85.0)
                        st[0] = float(pan_sign * 10.0 * np.sin(prog * np.pi))
                        st[1] = float(-98.6 + 100.0 * np.sin(prog * np.pi * 0.7))
                        st[2] = float(98.6 - 70.0 * np.sin(prog * np.pi * 0.7))
                        st[5] = 35.0 if 0.25 < prog < 0.45 else (5.0 if 0.45 <= prog < 0.8 else (32.0 if prog >= 0.8 else 0.8))
                    img = np.full((480, 640, 3), 120, dtype=np.uint8)
                    # Static background geometry so camera-alignment correlation sees identical framing
                    img[20:180, 260:580] = (170, 190, 200)
                    img[80:260, 280:520] = (140, 175, 195)
                    if t >= 115:
                        # Put colored patch inside box ROI on final frames
                        img[150:220, 300:380] = (30, 180, 30) if pan_sign < 0 else (20, 20, 20)
                    d.add_frame({
                        "observation.state": st,
                        "action": st,
                        VIDEO_KEYS[0]: img,
                        VIDEO_KEYS[1]: 255 - img,
                        "task": task_str,
                    })
                d.save_episode()
            finalize_video_metadata(bdir)

        manifest = audit_dataset(src, review, keep_prefix=8, keep_suffix=15)
        assert len(manifest["episodes"]) == 2
        for ep in manifest["episodes"]:
            assert ep["decision"] == "keep", f"Expected clean keep, got {ep['decision']} {ep['flags']}"
            assert 20 <= ep["trim_start"] <= 26, f"Unexpected trim_start={ep['trim_start']}"
            assert ep["trim_end"] < 140, f"Expected suffix trimmed, got {ep['trim_end']}"

        build_clean_dataset(src, review, out, repo_id="local/clean_synth")
        assert (out / "clean_provenance.json").is_file()
        print("SELF_TEST_PASS")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Read-only audit, review sheet generator, and clean builder for SO-101 LeRobot v3.0 datasets")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", action="store_true", help="Scan --src-dir read-only, write review_manifest.json and anomaly contact sheets")
    mode.add_argument("--build", action="store_true", help="Build a brand-new merged & trimmed LeRobot v3.0 dataset from review_manifest.json")
    mode.add_argument("--self-test", action="store_true", help="Run offline synthetic self-test")

    p.add_argument("--src-dir", type=Path, default=Path(str(Path(os.environ.get("SO101_WORK_DIR", ".")) / "datasets/day1_raw")))
    p.add_argument("--review-dir", type=Path, default=Path("${WORK_DIR:-.}/datasets/20261211_clean_review"))
    p.add_argument("--out-dir", type=Path, default=Path("${WORK_DIR:-.}/datasets/so101_user_clean_20261211_v1"))
    p.add_argument("--repo-id", default="local/so101_user_clean_20261211_v1")
    p.add_argument("--keep-prefix", type=int, default=8, help="Frames to keep before first detected movement (default 8 = 0.27s)")
    p.add_argument("--keep-suffix", type=int, default=15, help="Frames to keep after last active movement (default 15 = 0.50s)")
    p.add_argument("--ref-batch", default=None, help="Optional substring matching reference batch for camera shift detection")
    p.add_argument("--include-review", action="store_true", help="In --build, include 'review' episodes in addition to 'keep'")
    p.add_argument("--include", default=None, help="Comma-separated episode IDs to force-include in --build (e.g. E001,E012)")
    p.add_argument("--exclude", default=None, help="Comma-separated episode IDs to force-exclude in --build (e.g. E045,E099)")
    p.add_argument("--no-trim", action="store_true", help="Disable head/tail idle trimming in --build")
    p.add_argument("--overwrite", action="store_true", help="Overwrite --out-dir if it already exists")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.audit:
        audit_dataset(
            args.src_dir,
            args.review_dir,
            keep_prefix=args.keep_prefix,
            keep_suffix=args.keep_suffix,
            ref_batch_hint=args.ref_batch,
        )
        return 0
    if args.build:
        build_clean_dataset(
            args.src_dir,
            args.review_dir,
            args.out_dir,
            repo_id=args.repo_id,
            include_review=args.include_review,
            include_ids=parse_id_set(args.include),
            exclude_ids=parse_id_set(args.exclude),
            no_trim=args.no_trim,
            overwrite=args.overwrite,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
