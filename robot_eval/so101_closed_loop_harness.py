#!/usr/bin/env python3
"""Read-only check and guarded closed-loop runner for SO-101 follower + pi0.5 HTTP server.

Default mode is strictly read-only (never enables torque, never writes motor positions).
Pass --move to execute closed-loop actions after verifying the read-only preview images,
starting joint state, and raw /infer predictions.

NOTE: Written offline without direct access to ~/workspace/lerobot043-clean or the robot.
Review the LeRobot 0.4.3 imports and run read-only mode first on macOS.
"""

from __future__ import annotations

import argparse
import base64
import json
import signal
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CALIB_FILE = Path(
    "${LEROBOT_CALIB_DIR:-~/.cache/huggingface/lerobot/calibration}/"
    "robots/so101_follower/so101_follower_043_20261206_164513.json"
)

MOTOR_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
STATE_KEYS = tuple(f"{m}.pos" for m in MOTOR_NAMES)

# 57-episode demo folded-start median (M100 normalized units).
# Earlier user reading was [-0.5, -98.6, 97.8, 55.7, 0.6, 0.9].
FOLDED_REF = np.array([1.1, -98.6, 98.6, 54.5, 3.4, 0.8], dtype=np.float64)
# Safe resting folded target centered on clean 20261211 start distribution (max diff from FOLDED_REF = 3.4).
PARK_FOLDED = np.array([0.0, -98.6, 98.6, 52.0, 0.0, 0.8], dtype=np.float64)
ABS_LOW = np.array([-100.0, -100.0, -100.0, -100.0, -100.0, 0.0], dtype=np.float64)
ABS_HIGH = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0], dtype=np.float64)

EXPECTED_CHUNK = (50, 6)
WARMUP_MIN_SECONDS = 1.0
WARMUP_MIN_FRAMES = 25

TASKS = {
    "bear": "Pick up the bear and place it into the box",
    "snail": "Pick up the snail and place it into the box",
}

LAYOUT_CYCLE = ("std", "swap")
OUTCOME_LABELS = {
    3: ("box_ok", True, True, True, "成功入盒"),
    2: ("grasp_only", True, True, False, "抓起但未入盒"),
    1: ("target_only", True, False, False, "选对目标未抓起"),
    0: ("fail", False, False, False, "选错/失败/中止"),
}


def fmt_vec(vec: np.ndarray) -> str:
    return "[" + ", ".join(f"{float(x):6.2f}" for x in vec) + "]"


def sanitize_slug(text: str, max_len: int = 32) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in text.strip())
    cleaned = cleaned.strip("_")
    return cleaned[:max_len] or "custom"


def infer_model_label(ckpt: str | None, slot: str | None = None) -> str:
    """Derive a concise readable model tag (e.g. V0_021505 / V1_trueq_008753) from server ckpt path."""
    ckpt_str = (ckpt or "").strip()
    step_tag = ""
    if ckpt_str:
        parts = [p for p in Path(ckpt_str).parts if p]
        for i, p in enumerate(parts):
            if p == "checkpoints" and i + 1 < len(parts):
                step_tag = parts[i + 1]
                break
    low = ckpt_str.lower()
    base = ""
    if "v1_trueq" in low:
        base = "V1_trueq"
    elif "v1_strict" in low:
        base = "V1_strict"
    elif "raw_20261211" in low:
        base = "V0"
    elif slot:
        base = slot
    elif ckpt_str:
        # Fall back to outputs/<run_name> directory name if present.
        parts = [p for p in Path(ckpt_str).parts if p]
        for i, p in enumerate(parts):
            if p == "outputs" and i + 1 < len(parts):
                base = parts[i + 1]
                break
        if not base:
            base = Path(ckpt_str).parent.name or "model"
    else:
        base = "unknown"
    if step_tag and step_tag not in base:
        return f"{base}_{step_tag}"
    return base


def fetch_server_status(base_url: str, timeout: float) -> tuple[str, dict[str, Any]]:
    url = base_url.rstrip("/") + "/"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace").strip()
        if resp.status != 200 or "ready" not in body.lower():
            raise RuntimeError(f"GET {url} returned status={resp.status}, body={body!r}")
        try:
            info = json.loads(body)
            if not isinstance(info, dict):
                info = {"raw": body}
        except json.JSONDecodeError:
            info = {"raw": body}
        return body, info


def check_server_ready(base_url: str, timeout: float) -> str:
    body, _ = fetch_server_status(base_url, timeout)
    return body


def switch_router_slot(base_url: str, slot: str, timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        base_url.rstrip("/") + "/switch",
        data=json.dumps({"slot": slot}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace").strip()
        if resp.status != 200:
            raise RuntimeError(f"POST /switch failed: status={resp.status}, body={raw[:300]!r}")
        info = json.loads(raw)
        if not isinstance(info, dict) or not info.get("ok"):
            raise RuntimeError(f"POST /switch returned error: {raw[:300]!r}")
        return info


class ModelSwitcher:
    """Manages fast switching across either an A/B router (/switch) or multiple --model-url endpoints."""

    def __init__(
        self,
        default_url: str,
        model_urls: list[str] | None,
        initial_slot: str | None,
        timeout: float,
    ) -> None:
        self.timeout = timeout
        self.mode = "single"  # "single" | "router" | "multi_url"
        self.router_url: str | None = None
        self.slots: dict[str, dict[str, Any]] = {}
        self.slot_order: list[str] = []
        self.active_slot: str = "default"
        self.active_url: str = default_url.rstrip("/")
        self.active_ckpt: str = ""
        self.active_sha256: str = ""
        self.active_backend_url: str = ""
        self.active_slot_meta: dict[str, Any] = {}
        self.active_raw_body: str = ""

        if model_urls:
            self.mode = "multi_url"
            for spec in model_urls:
                if "=" not in spec:
                    raise ValueError(f"--model-url must be NAME=URL, got {spec!r}")
                name, url = spec.split("=", 1)
                name = name.strip()
                url = url.strip().rstrip("/")
                if not name or not url:
                    raise ValueError(f"Invalid --model-url spec: {spec!r}")
                body, info = fetch_server_status(url, timeout)
                self.slots[name] = {
                    "url": url,
                    "ckpt": str(info.get("ckpt") or ""),
                    "adapter_sha256": str(info.get("adapter_sha256") or ""),
                    "backend_url": str(info.get("backend_url") or url),
                    "meta": info,
                    "raw_body": body,
                }
                if name not in self.slot_order:
                    self.slot_order.append(name)
            target = initial_slot or self.slot_order[0]
            if target not in self.slots:
                raise ValueError(f"--model-slot {target!r} not in {self.slot_order}")
            self._apply_multi_slot(target)
        else:
            self.probe_single_or_router(default_url, initial_slot=initial_slot)

    def _apply_multi_slot(self, slot: str) -> None:
        entry = self.slots[slot]
        self.active_slot = slot
        self.active_url = entry["url"]
        self.active_ckpt = entry["ckpt"]
        self.active_sha256 = str(entry.get("adapter_sha256") or "")
        self.active_backend_url = str(entry.get("backend_url") or entry["url"])
        self.active_slot_meta = entry.get("meta") if isinstance(entry.get("meta"), dict) else {}
        self.active_raw_body = entry["raw_body"]

    def probe_single_or_router(self, url: str, *, initial_slot: str | None = None) -> None:
        url = url.rstrip("/")
        body, info = fetch_server_status(url, self.timeout)
        slots_info = info.get("slots")
        if isinstance(slots_info, dict) and slots_info:
            self.mode = "router"
            self.router_url = url
            self.slots = {}
            self.slot_order = []
            for name, meta in slots_info.items():
                meta_d = meta if isinstance(meta, dict) else {}
                self.slots[str(name)] = {
                    "url": url,
                    "ckpt": str(meta_d.get("ckpt") or ""),
                    "adapter_sha256": str(meta_d.get("adapter_sha256") or ""),
                    "backend_url": str(meta_d.get("url") or url),
                    "meta": meta_d,
                }
                self.slot_order.append(str(name))
            cur_slot = str(info.get("active_slot") or self.slot_order[0])
            self.active_slot = cur_slot
            self.active_url = url
            cur_entry = self.slots.get(cur_slot, {})
            self.active_ckpt = str(info.get("ckpt") or cur_entry.get("ckpt") or "")
            self.active_sha256 = str(info.get("adapter_sha256") or cur_entry.get("adapter_sha256") or "")
            self.active_backend_url = str(info.get("backend_url") or cur_entry.get("backend_url") or url)
            self.active_slot_meta = cur_entry.get("meta") if isinstance(cur_entry.get("meta"), dict) else {}
            self.active_raw_body = body
            if initial_slot and initial_slot != cur_slot:
                self.switch_to(initial_slot)
        else:
            self.mode = "single"
            self.router_url = None
            slot_name = initial_slot or infer_model_label(str(info.get("ckpt") or ""), None)
            self.slots = {
                slot_name: {
                    "url": url,
                    "ckpt": str(info.get("ckpt") or ""),
                    "adapter_sha256": str(info.get("adapter_sha256") or ""),
                    "backend_url": url,
                    "meta": info,
                    "raw_body": body,
                }
            }
            self.slot_order = [slot_name]
            self.active_slot = slot_name
            self.active_url = url
            self.active_ckpt = str(info.get("ckpt") or "")
            self.active_sha256 = str(info.get("adapter_sha256") or "")
            self.active_backend_url = url
            self.active_slot_meta = info
            self.active_raw_body = body

    @property
    def active_label(self) -> str:
        return infer_model_label(self.active_ckpt, self.active_slot)

    @property
    def request_model_slot(self) -> str | None:
        return self.active_slot if self.mode == "router" else None

    def format_active_fingerprint(self) -> str:
        parts = [f"slot={self.active_slot}", f"backend={self.active_backend_url or self.active_url}"]
        if self.active_sha256:
            parts.append(f"sha={self.active_sha256}")
        m = self.active_slot_meta
        q01 = m.get("pre_action_q01")
        q99 = m.get("pre_action_q99")
        if isinstance(q01, list) and isinstance(q99, list) and len(q01) >= 6 and len(q99) >= 6:
            parts.append(f"pan_q=[{q01[0]:.2f},{q99[0]:.2f}]")
            parts.append(f"roll_q=[{q01[4]:.2f},{q99[4]:.2f}]")
        if m.get("lora_r") is not None:
            parts.append(f"lora_r={m['lora_r']}")
        return " | ".join(parts)

    def refresh_active(self) -> None:
        """Re-probe the active endpoint right before a trial so logged ckpt is ground-truth verified."""
        if self.mode == "router" and self.router_url:
            body, info = fetch_server_status(self.router_url, self.timeout)
            self.active_raw_body = body
            slots_info = info.get("slots")
            if isinstance(slots_info, dict) and self.active_slot in slots_info:
                meta = slots_info[self.active_slot]
                if isinstance(meta, dict):
                    if meta.get("ckpt"):
                        self.active_ckpt = str(meta["ckpt"])
                    self.active_sha256 = str(meta.get("adapter_sha256") or "")
                    self.active_backend_url = str(meta.get("url") or self.router_url)
                    self.active_slot_meta = meta
                    self.slots[self.active_slot].update({
                        "ckpt": self.active_ckpt,
                        "adapter_sha256": self.active_sha256,
                        "backend_url": self.active_backend_url,
                        "meta": meta,
                    })
            elif info.get("ckpt"):
                self.active_ckpt = str(info["ckpt"])
        elif self.mode == "multi_url":
            body, info = fetch_server_status(self.active_url, self.timeout)
            self.active_raw_body = body
            self.active_ckpt = str(info.get("ckpt") or "")
            self.active_sha256 = str(info.get("adapter_sha256") or "")
            self.active_backend_url = str(info.get("backend_url") or self.active_url)
            self.active_slot_meta = info
            self.slots[self.active_slot].update({
                "ckpt": self.active_ckpt,
                "adapter_sha256": self.active_sha256,
                "backend_url": self.active_backend_url,
                "meta": info,
                "raw_body": body,
            })
        else:
            self.probe_single_or_router(self.active_url)

    def switch_to(self, target: str | None = None) -> str:
        """Switch to named slot or cycle to the next slot (or re-probe if single mode)."""
        if self.mode == "single":
            self.probe_single_or_router(self.active_url)
            return self.active_slot
        if target is None:
            idx = self.slot_order.index(self.active_slot) if self.active_slot in self.slot_order else -1
            target = self.slot_order[(idx + 1) % len(self.slot_order)]
        if target not in self.slots:
            raise ValueError(f"Unknown model slot {target!r}; available: {self.slot_order}")
        if self.mode == "router" and self.router_url:
            info = switch_router_slot(self.router_url, target, self.timeout)
            got_slot = str(info.get("active_slot") or "")
            if got_slot != target:
                raise RuntimeError(f"Router switch verification failed: requested {target!r}, got {got_slot!r}")
            self.active_slot = got_slot
            self.active_ckpt = str(info.get("ckpt") or "")
            self.active_sha256 = str(info.get("adapter_sha256") or "")
            self.active_backend_url = str(info.get("backend_url") or self.router_url)
            slots_info = info.get("slots")
            if isinstance(slots_info, dict) and isinstance(slots_info.get(got_slot), dict):
                self.active_slot_meta = slots_info[got_slot]
            self.active_raw_body = json.dumps(info, ensure_ascii=False)
            self.slots[self.active_slot].update({
                "ckpt": self.active_ckpt,
                "adapter_sha256": self.active_sha256,
                "backend_url": self.active_backend_url,
                "meta": self.active_slot_meta,
            })
            return self.active_slot
        # multi_url
        self._apply_multi_slot(target)
        self.refresh_active()
        return self.active_slot

    def describe_slots(self) -> str:
        parts = []
        for s in self.slot_order:
            mark = "*" if s == self.active_slot else " "
            lbl = infer_model_label(self.slots[s].get("ckpt"), s)
            sha = self.slots[s].get("adapter_sha256") or ""
            sha_s = f" #{sha[:8]}" if sha else ""
            parts.append(f"[{mark}{s}: {lbl}{sha_s}]")
        return "  ".join(parts)


def call_infer(
    base_url: str,
    side_jpg: bytes,
    eye_jpg: bytes,
    state: np.ndarray,
    task: str,
    timeout: float,
    model_slot: str | None = None,
    expected_ckpt: str | None = None,
    return_meta: bool = False,
) -> Any:
    payload: dict[str, Any] = {
        "side": base64.b64encode(side_jpg).decode("ascii"),
        "eye_in_hand": base64.b64encode(eye_jpg).decode("ascii"),
        "state": [float(x) for x in state],
        "task": task,
    }
    if model_slot:
        payload["model_slot"] = model_slot
    req = urllib.request.Request(
        base_url.rstrip("/") + "/infer",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        if resp.status != 200:
            raise RuntimeError(f"POST /infer failed: status={resp.status}, body={raw[:300]!r}")
    rtt_ms = (time.perf_counter() - t0) * 1000.0

    data = json.loads(raw)
    action = np.asarray(data["action"], dtype=np.float64)
    if action.shape != EXPECTED_CHUNK:
        raise RuntimeError(f"Unexpected action shape {action.shape}, expected {EXPECTED_CHUNK}")
    if not np.isfinite(action).all():
        raise RuntimeError("Server returned NaN/Inf in action chunk")

    # Strict runtime verification: abort immediately if router/server replied from wrong slot or wrong ckpt!
    resp_slot = data.get("model_slot")
    resp_ckpt = data.get("ckpt")
    if model_slot and resp_slot is not None and str(resp_slot) != str(model_slot):
        raise RuntimeError(
            f"MODEL SWITCH MISMATCH: requested slot={model_slot!r} but server answered slot={resp_slot!r} (ckpt={resp_ckpt!r})"
        )
    if expected_ckpt and resp_ckpt is not None and str(resp_ckpt) != str(expected_ckpt):
        raise RuntimeError(
            f"CKPT MISMATCH: expected ckpt={expected_ckpt!r} but server answered ckpt={resp_ckpt!r}"
        )

    infer_ms = float(data["infer_ms"]) if "infer_ms" in data and data["infer_ms"] is not None else None
    if return_meta:
        resp_meta = {
            "model_slot": resp_slot,
            "backend_url": data.get("backend_url"),
            "ckpt": resp_ckpt,
            "adapter_sha256": data.get("adapter_sha256"),
            "slot_infer_count": data.get("slot_infer_count"),
        }
        return action, infer_ms, rtt_ms, resp_meta
    return action, infer_ms, rtt_ms


def verify_model_slots_live(
    switcher: ModelSwitcher,
    side_jpg: bytes,
    eye_jpg: bytes,
    state: np.ndarray,
    task_text: str,
    timeout: float,
) -> dict[str, dict[str, Any]]:
    """Read-only proof across all configured slots on the EXACT same frame/state/task (moves zero motors)."""
    orig_slot = switcher.active_slot
    results: dict[str, dict[str, Any]] = {}
    print(f"\n=== [VERIFY SWITCH] 同一观测双模型实测核验 (task={task_text!r}) ===")
    try:
        for slot in switcher.slot_order:
            switcher.switch_to(slot)
            action, infer_ms, rtt_ms, rmeta = call_infer(
                switcher.active_url,
                side_jpg,
                eye_jpg,
                state,
                task_text,
                timeout,
                model_slot=switcher.request_model_slot,
                expected_ckpt=switcher.active_ckpt or None,
                return_meta=True,
            )
            results[slot] = {
                "label": switcher.active_label,
                "ckpt": switcher.active_ckpt,
                "sha256": rmeta.get("adapter_sha256") or switcher.active_sha256,
                "backend_url": rmeta.get("backend_url") or switcher.active_backend_url,
                "slot_infer_count": rmeta.get("slot_infer_count"),
                "infer_ms": infer_ms,
                "rtt_ms": rtt_ms,
                "action": action,
            }
            print(f"  [{slot}] {switcher.active_label}  ({switcher.format_active_fingerprint()})")
            print(f"       ckpt    : {switcher.active_ckpt}")
            print(f"       infer   : {infer_ms:.1f}ms (rtt={rtt_ms:.1f}ms, count={rmeta.get('slot_infer_count')})")
            print(f"       raw[0]  : {fmt_vec(action[0])}")
            print(f"       raw[14] : {fmt_vec(action[14])}")
            print(f"       raw[49] : {fmt_vec(action[49])}")
    finally:
        if switcher.mode != "single" and switcher.active_slot != orig_slot:
            switcher.switch_to(orig_slot)

    if len(switcher.slot_order) >= 2:
        s0, s1 = switcher.slot_order[0], switcher.slot_order[1]
        r0, r1 = results[s0], results[s1]
        d = np.abs(r1["action"] - r0["action"])
        ckpt_diff = r0["ckpt"] != r1["ckpt"]
        sha_diff = bool(r0["sha256"] and r1["sha256"] and r0["sha256"] != r1["sha256"])
        print(
            f"  [DIFF {s1} vs {s0}] ckpt_distinct={ckpt_diff}  sha256_distinct={sha_diff}  "
            f"max|d_step0|={float(d[0].max()):.2f}  max|d_chunk50|={float(d.max()):.2f}"
        )
    print("=== [VERIFY SWITCH] 核验完成（已恢复原槽位，未驱动任何舵机） ===\n")
    return results


def open_and_warmup_camera(index: int, width: int, height: int, fps: int, label: str) -> Any:
    """Open LeRobot OpenCVCamera in RGB mode and discard frames until >=1.0s and >=25 frames."""
    from lerobot.cameras.configs import ColorMode
    from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

    cfg = OpenCVCameraConfig(
        index_or_path=index,
        width=width,
        height=height,
        fps=fps,
        color_mode=ColorMode.RGB,
    )
    cam = OpenCVCamera(cfg)
    cam.connect(warmup=False)

    t0 = time.perf_counter()
    discarded = 0
    while discarded < WARMUP_MIN_FRAMES or (time.perf_counter() - t0) < WARMUP_MIN_SECONDS:
        _ = cam.read()
        discarded += 1
    elapsed = time.perf_counter() - t0
    print(f"[cam:{label}] index={index} ready ({width}x{height}@{fps}), discarded={discarded} in {elapsed:.2f}s")
    return cam


def capture_jpeg_from_rgb_cam(cam: Any, jpeg_quality: int) -> bytes:
    """Read RGB frame from LeRobot OpenCVCamera and do exactly ONE RGB->BGR before JPEG encode."""
    frame_rgb = cam.read()
    if frame_rgb is None or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise RuntimeError(f"Invalid camera frame: {None if frame_rgb is None else frame_rgb.shape}")
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg', ...) failed")
    return buf.tobytes()


def build_follower(port: str) -> Any:
    """Instantiate SO101Follower pinned strictly to CALIB_FILE (no recalibration allowed)."""
    if not CALIB_FILE.is_file():
        raise FileNotFoundError(f"Required calibration file not found: {CALIB_FILE}")
    if not Path(port).exists():
        raise FileNotFoundError(f"Serial port not found: {port}")

    from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig

    cfg = SO101FollowerConfig(
        id=CALIB_FILE.stem,
        port=port,
        calibration_dir=CALIB_FILE.parent,
        # Relative clamping (when --max-rel > 0) is applied explicitly in clamp_action()
        # so logged `sent` matches the exact Goal_Position written without a duplicate bus read.
        max_relative_target=None,
        use_degrees=False,
        disable_torque_on_disconnect=False,
        cameras={},
    )
    robot = SO101Follower(cfg)
    if robot.calibration_fpath.resolve() != CALIB_FILE.resolve():
        raise RuntimeError(
            f"Calibration path mismatch: got {robot.calibration_fpath}, expected {CALIB_FILE}"
        )
    if not robot.calibration:
        raise RuntimeError(f"Loaded empty calibration from {CALIB_FILE}")
    return robot


def connect_bus_readonly(robot: Any) -> dict[str, int]:
    """Connect serial bus read-only without recalibrating or writing Torque_Enable."""
    robot.bus.connect()
    # Ensure the bus carries the file-loaded calibration before is_calibrated / normalized reads.
    robot.bus.calibration = robot.calibration

    if not robot.is_calibrated:
        raise RuntimeError(
            "Motor EEPROM calibration does not match CALIB_FILE. "
            "Refusing to run or recalibrate — double-check port (follower vs leader) and calibration file."
        )

    torque_raw = robot.bus.sync_read("Torque_Enable", normalize=False)
    torque_state = {m: int(torque_raw[m]) for m in MOTOR_NAMES}
    print(f"[robot] calibrated=True torque={torque_state}")
    return torque_state


def engage_move_torque(
    robot: Any,
    torque_state: dict[str, int],
    allow_cold_torque: bool,
    run_connect: bool,
) -> dict[str, int]:
    """Verify torqued handover (or explicitly enable/configure torque) right before closing the loop."""
    if run_connect:
        if not allow_cold_torque:
            raise RuntimeError("--run-connect may toggle torque inside configure(); pass --allow-cold-torque too.")
        # Avoid DeviceAlreadyConnectedError from the preceding read-only inspection.
        robot.bus.disconnect(disable_torque=False)
        # Strictly calibrate=False. Note: SO101Follower.configure() typically wraps PID writes
        # inside torque_disabled(), so keep the arm resting folded and emergency power cut ready.
        robot.connect(calibrate=False)
        if not robot.is_calibrated:
            raise RuntimeError("Calibration mismatch after connect(calibrate=False); refusing to move.")
        torque_raw = robot.bus.sync_read("Torque_Enable", normalize=False)
        torque_state = {m: int(torque_raw[m]) for m in MOTOR_NAMES}
        print(f"[robot] connect(calibrate=False) completed, torque={torque_state}")
        return torque_state

    disabled = [m for m, val in torque_state.items() if val == 0]
    if disabled and not allow_cold_torque:
        raise RuntimeError(
            f"Motors without torque enabled: {disabled}. "
            "Default --move only accepts an already-torqued follower handover (max_rel cannot limit "
            "initial torque-on). Either hand over from a held session, or pass --allow-cold-torque "
            "while the arm is resting folded with emergency power cut ready."
        )
    # Sync raw Goal_Position to current Present_Position before enabling/holding torque.
    raw_pos = robot.bus.sync_read("Present_Position", normalize=False)
    robot.bus.sync_write("Goal_Position", raw_pos, normalize=False)
    if disabled:
        robot.bus.enable_torque()
        torque_raw = robot.bus.sync_read("Torque_Enable", normalize=False)
        torque_state = {m: int(torque_raw[m]) for m in MOTOR_NAMES}
        print(f"[robot] synced Goal_Position=Present_Position and enabled torque: {torque_state}")
    else:
        print("[robot] handover verified: synced Goal_Position=Present_Position (all motors torqued)")
    return torque_state


def read_state(robot: Any) -> np.ndarray:
    pos = robot.bus.sync_read("Present_Position")
    state = np.array([float(pos[m]) for m in MOTOR_NAMES], dtype=np.float64)
    if not np.isfinite(state).all():
        raise RuntimeError(f"Non-finite state read from follower: {state}")
    return state


def check_raw_body_safety(
    raw_step: np.ndarray,
    cur_state: np.ndarray,
    max_bound_overshoot: float,
    max_start_lead: float | None = None,
) -> str | None:
    """Check body axes (indices 0..4) BEFORE absolute and relative clamping."""
    lead_limit = max_bound_overshoot if max_start_lead is None else max_start_lead
    diffs = raw_step[:5] - cur_state[:5]
    worst_jump_idx = int(np.argmax(np.abs(diffs)))
    worst_jump = float(abs(diffs[worst_jump_idx]))
    if worst_jump > lead_limit:
        return (
            f"body start lead > {lead_limit:.1f} on {MOTOR_NAMES[worst_jump_idx]}: "
            f"raw={raw_step[worst_jump_idx]:.2f}, cur={cur_state[worst_jump_idx]:.2f}, "
            f"diff={diffs[worst_jump_idx]:+.2f}"
        )
    low_over = ABS_LOW[:5] - raw_step[:5]
    high_over = raw_step[:5] - ABS_HIGH[:5]
    overshoot = np.maximum(low_over, high_over)
    worst_over_idx = int(np.argmax(overshoot))
    if float(overshoot[worst_over_idx]) > max_bound_overshoot:
        return (
            f"body bound overshoot > {max_bound_overshoot:.1f} on {MOTOR_NAMES[worst_over_idx]}: "
            f"raw={raw_step[worst_over_idx]:.2f} outside [{ABS_LOW[worst_over_idx]:.0f}, {ABS_HIGH[worst_over_idx]:.0f}]"
        )
    return None


def is_folded(state: np.ndarray) -> bool:
    return bool(state[1] <= -96.0 and state[2] >= 94.0)


def check_chunk_safety(
    action: np.ndarray,
    obs_state: np.ndarray,
    exec_steps: int,
    max_bound_overshoot: float,
    max_start_lead: float,
    max_step_delta: float,
) -> str | None:
    """Validate chunk start lead, body bound overshoot, and single-step smoothness."""
    err = check_raw_body_safety(action[0], obs_state, max_bound_overshoot, max_start_lead=max_start_lead)
    if err is not None:
        return err
    body = action[:exec_steps, :5]
    overshoot = np.maximum(ABS_LOW[:5] - body, body - ABS_HIGH[:5])
    max_over_flat = int(np.argmax(overshoot))
    step_i, axis_i = divmod(max_over_flat, 5)
    if float(overshoot[step_i, axis_i]) > max_bound_overshoot:
        return (
            f"body bound overshoot > {max_bound_overshoot:.1f} at step={step_i} on {MOTOR_NAMES[axis_i]}: "
            f"raw={body[step_i, axis_i]:.2f}"
        )
    if exec_steps > 1:
        deltas = np.abs(np.diff(body, axis=0))
        max_d_flat = int(np.argmax(deltas))
        ds_i, da_i = divmod(max_d_flat, 5)
        if float(deltas[ds_i, da_i]) > max_step_delta:
            return (
                f"body step spike > {max_step_delta:.1f} at step={ds_i}->{ds_i + 1} on {MOTOR_NAMES[da_i]}: "
                f"{body[ds_i, da_i]:.2f}->{body[ds_i + 1, da_i]:.2f}"
            )
    return None


def check_tracking_lag(raw_step: np.ndarray, cur_state: np.ndarray, max_track_lag: float) -> str | None:
    """Abort if cumulative mid-chunk lag between smooth target and live state exceeds limit."""
    diffs = raw_step[:5] - cur_state[:5]
    idx = int(np.argmax(np.abs(diffs)))
    if float(abs(diffs[idx])) > max_track_lag:
        return (
            f"body tracking lag > {max_track_lag:.1f} on {MOTOR_NAMES[idx]}: "
            f"raw={raw_step[idx]:.2f}, cur={cur_state[idx]:.2f}, diff={diffs[idx]:+.2f}"
        )
    return None


def clamp_action(raw_step: np.ndarray, cur_state: np.ndarray, max_rel: float) -> np.ndarray:
    abs_clipped = np.clip(raw_step, ABS_LOW, ABS_HIGH)
    if max_rel <= 0.0:
        return abs_clipped
    rel_clipped = cur_state + np.clip(abs_clipped - cur_state, -max_rel, max_rel)
    return np.clip(rel_clipped, ABS_LOW, ABS_HIGH)


def summarize_chunk(
    label: str,
    task: str,
    state: np.ndarray,
    action: np.ndarray,
    infer_ms: float | None,
    rtt_ms: float,
    max_rel: float,
    exec_steps: int,
    max_body_jump: float,
) -> dict[str, Any]:
    raw0 = action[0]
    diff0 = raw0 - state
    clamped0 = clamp_action(raw0, state, max_rel)
    disp0 = clamped0 - state
    step_deltas = np.abs(np.diff(action, axis=0))
    oob_exec = np.argwhere((action[:exec_steps] < ABS_LOW) | (action[:exec_steps] > ABS_HIGH))
    safety_err = check_raw_body_safety(raw0, state, max_body_jump)

    print(f"\n=== /infer [{label}] ===")
    print(f"  task:        {task!r}")
    print(f"  latency:     infer_ms={infer_ms if infer_ms is not None else 'n/a'}  rtt_ms={rtt_ms:.1f}")
    print(f"  shape:       {action.shape}  finite=True")
    print(f"  state:       {fmt_vec(state)}")
    print(f"  raw[0]:      {fmt_vec(raw0)}")
    print(f"  raw[0]-st:   {fmt_vec(diff0)}  (max_all={np.max(np.abs(diff0)):.2f}, max_body={np.max(np.abs(diff0[:5])):.2f}; demo med=2.74 p95=17.27)")
    print(f"  clamped[0]:  {fmt_vec(clamped0)}  (disp={fmt_vec(disp0)}, max_disp={np.max(np.abs(disp0)):.2f})")
    print(f"  raw[{exec_steps - 1:2d}]:     {fmt_vec(action[exec_steps - 1])}")
    print(f"  raw[49]:     {fmt_vec(action[49])}")
    print(f"  max|d_step|: all50={float(step_deltas.max()):.2f}  exec{exec_steps}={float(step_deltas[:max(1, exec_steps - 1)].max()):.2f}")
    if len(oob_exec) > 0:
        axes = sorted({MOTOR_NAMES[int(j)] for _, j in oob_exec})
        print(f"  oob(0..{exec_steps - 1}): {len(oob_exec)} entries on {axes}")
    else:
        print(f"  oob(0..{exec_steps - 1}): none")
    print(f"  safety_chk:  {'PASS' if safety_err is None else 'FAIL -> ' + safety_err}")

    return {
        "label": label,
        "task": task,
        "infer_ms": infer_ms,
        "rtt_ms": rtt_ms,
        "state": state.tolist(),
        "raw_action": action.tolist(),
        "clamped_step0": clamped0.tolist(),
        "max_abs_diff0_all": float(np.max(np.abs(diff0))),
        "max_abs_diff0_body": float(np.max(np.abs(diff0[:5]))),
        "safety_error": safety_err,
    }


def hold_current_position(robot: Any) -> None:
    try:
        raw_pos = robot.bus.sync_read("Present_Position", normalize=False)
        robot.bus.sync_write("Goal_Position", raw_pos, normalize=False)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] failed to sync hold Goal_Position: {exc}", file=sys.stderr)


def safe_input(prompt: str) -> str | None:
    """Read a line from stdin with default SIGINT handling so Ctrl-C cancels cleanly."""
    prev_handler = signal.getsignal(signal.SIGINT)
    try:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        return input(prompt)
    except (KeyboardInterrupt, EOFError):
        print()
        return None
    finally:
        signal.signal(signal.SIGINT, prev_handler)


def confirm_and_relax_prompt() -> bool:
    """Require explicit hand-support confirmation (empty Enter) before disabling torque."""
    ans = safe_input(
        "[relax] 请先用手托住机械臂！确认已托稳后直接按回车立即卸力矩（输入其他字符或 Ctrl-C 取消）: "
    )
    return ans is not None and ans == ""


def move_smooth_to(
    robot: Any,
    target: np.ndarray,
    *,
    speed_per_s: float = 45.0,
    hz: float = 30.0,
    max_lag: float = 25.0,
    label: str = "move",
) -> bool:
    """Smoothly ramp all 6 joints to `target` with local Ctrl-C interrupt and body obstruction check."""
    target_vec = np.clip(np.asarray(target, dtype=np.float64), ABS_LOW, ABS_HIGH)
    start = read_state(robot)
    diff = target_vec - start
    max_delta = float(np.max(np.abs(diff)))
    if max_delta < 0.5:
        return True

    step_limit = max(float(speed_per_s) / float(hz), 0.25)
    n_steps = max(1, int(np.ceil(max_delta / step_limit)))
    dt = 1.0 / float(hz)

    interrupted = False
    prev_handler = signal.getsignal(signal.SIGINT)

    def _on_sigint(_sig: int, _frame: Any) -> None:
        nonlocal interrupted
        interrupted = True
        print(f"\n[park] Ctrl-C received during {label}; holding current position...", file=sys.stderr)

    signal.signal(signal.SIGINT, _on_sigint)
    try:
        for step_idx in range(1, n_steps + 1):
            if interrupted:
                hold_current_position(robot)
                return False
            t0 = time.perf_counter()
            cur = read_state(robot)
            alpha = step_idx / n_steps
            wp = np.clip(start + alpha * diff, ABS_LOW, ABS_HIGH)
            body_lag = np.abs(wp[:5] - cur[:5])
            worst_idx = int(np.argmax(body_lag))
            if float(body_lag[worst_idx]) > max_lag:
                print(
                    f"[park] ABORT ({label}): body lag > {max_lag:.1f} on {MOTOR_NAMES[worst_idx]} "
                    f"(wp={wp[worst_idx]:.2f}, cur={cur[worst_idx]:.2f}, diff={wp[worst_idx] - cur[worst_idx]:+.2f})",
                    file=sys.stderr,
                )
                hold_current_position(robot)
                return False
            action_dict = {k: float(v) for k, v in zip(STATE_KEYS, wp)}
            robot.send_action(action_dict)
            remaining = dt - (time.perf_counter() - t0)
            if remaining > 0:
                time.sleep(remaining)
        return not interrupted
    except Exception as exc:  # noqa: BLE001
        print(f"[park] ERROR during {label}: {exc}", file=sys.stderr)
        hold_current_position(robot)
        return False
    finally:
        signal.signal(signal.SIGINT, prev_handler)


def return_to_folded(
    robot: Any,
    *,
    hz: float = 30.0,
    speed_per_s: float = 45.0,
    max_lag: float = 25.0,
    settle_s: float = 0.25,
) -> bool:
    """Two-stage smooth return to PARK_FOLDED: clear table/box upward first, then fold back."""
    cur = read_state(robot)
    print(f"[park] starting smooth return from {fmt_vec(cur)} -> {fmt_vec(PARK_FOLDED)} (Ctrl-C to stop)")

    # Stage 1: if upper arm is lowered or elbow is extended, lift up/back and close gripper first
    # while holding pan/wrist steady so the forearm clears the box and objects cleanly.
    if cur[1] > -35.0 or cur[2] < 45.0:
        clear_wp = cur.copy()
        clear_wp[1] = min(cur[1], -35.0)
        clear_wp[2] = max(cur[2], 45.0)
        clear_wp[5] = float(PARK_FOLDED[5])
        print(f"[park] stage 1/2 (clearance lift): -> {fmt_vec(clear_wp)}")
        ok = move_smooth_to(
            robot,
            clear_wp,
            speed_per_s=min(speed_per_s, 40.0),
            hz=hz,
            max_lag=max_lag,
            label="clearance-lift",
        )
        if not ok:
            return False

    # Stage 2: fold smoothly to resting PARK_FOLDED pose.
    print(f"[park] stage 2/2 (fold): -> {fmt_vec(PARK_FOLDED)}")
    ok = move_smooth_to(
        robot,
        PARK_FOLDED,
        speed_per_s=speed_per_s,
        hz=hz,
        max_lag=max_lag,
        label="fold",
    )
    if not ok:
        return False

    # Brief settle, then lock Goal_Position to settled Present_Position to avoid straining end-stops.
    if settle_s > 0:
        time.sleep(settle_s)
    final_state = read_state(robot)
    hold_current_position(robot)

    final_err = float(np.max(np.abs(final_state[:5] - PARK_FOLDED[:5])))
    ref_diff = float(np.max(np.abs(final_state - FOLDED_REF)))
    if final_err > 15.0 or final_state[1] > -90.0 or final_state[2] < 88.0:
        print(
            f"[park] WARN: arm did not settle near folded pose: state={fmt_vec(final_state)} "
            f"(err_vs_park={final_err:.2f})",
            file=sys.stderr,
        )
        return False

    print(f"[park] folded pose reached: state={fmt_vec(final_state)} (max_diff_vs_ref={ref_diff:.2f})")
    return True


def handle_post_move_exit(robot: Any, args: argparse.Namespace, *, clean_finish: bool) -> bool:
    """Handle post-move park / safe relax behavior. Returns True iff torque should be disabled on exit."""
    hold_current_position(robot)

    if args.return_folded:
        if clean_finish:
            ok = return_to_folded(robot, hz=args.hz, speed_per_s=args.park_speed)
            if args.disable_torque_on_exit:
                if ok:
                    return True
                print("[post-move] 回折叠位未完成，为防砸落拒绝自动卸力矩，保持锁定。", file=sys.stderr)
                return False
            return False
        print("[post-move] 运行被中止/中断，未自动回折叠位（当前位置已锁定）。", file=sys.stderr)

    if args.disable_torque_on_exit and not args.return_folded:
        if args.no_exit_prompt or not sys.stdin.isatty():
            return True
        print("[post-move] 已指定 --disable-torque-on-exit，但机械臂尚未回折叠位。")
        if confirm_and_relax_prompt():
            return True
        print("[post-move] 已取消卸力矩，保持当前位置锁定。")
        return False

    if args.no_exit_prompt or not sys.stdin.isatty():
        return False

    print(
        "\n--- 运行结束，机械臂当前保持力矩锁定 ---\n"
        "  [f]    缓慢回到折叠位并保持力矩（推荐，可直接跑下一轮）\n"
        "  [foff] 缓慢回到折叠位并安全卸力矩\n"
        "  [off]  原地手动托住后立即卸力矩\n"
        "  [回车] 保持当前姿态锁定并退出"
    )
    while True:
        choice = safe_input("请选择 [f/foff/off/回车]: ")
        if choice is None:
            print("[post-move] 保持当前位置锁定并退出。")
            return False
        cmd = choice.strip().lower()
        if cmd == "":
            print("[post-move] 保持当前位置锁定并退出。")
            return False
        if cmd == "f":
            ok = return_to_folded(robot, hz=args.hz, speed_per_s=args.park_speed)
            if ok:
                return False
            print("[post-move] 回折叠位未完成，当前位置已锁定，请重新选择（或直接回车退出）。")
            continue
        if cmd == "foff":
            ok = return_to_folded(robot, hz=args.hz, speed_per_s=args.park_speed)
            if ok:
                return True
            print("[post-move] 回折叠位未完成，为防砸落拒绝自动卸力矩，请重新选择（或直接回车退出）。")
            continue
        if cmd == "off":
            if confirm_and_relax_prompt():
                return True
            print("[post-move] 已取消卸力矩，当前位置保持锁定。")
            continue
        print("无效选项，请输入 f、foff、off 或直接回车。")


def run_park_mode(args: argparse.Namespace) -> int:
    """Standalone --park mode: smoothly fold an already-torqued follower arm without cameras/server."""
    print("[mode] PARK (smooth return to folded pose)")
    print(f"[calib] {CALIB_FILE}")
    print(f"[port]  {args.port}")
    robot = None
    torque_active = False
    disable_torque = False
    try:
        robot = build_follower(args.port)
        torque_state = connect_bus_readonly(robot)
        cur = read_state(robot)
        print(f"[state]  cur ={fmt_vec(cur)}")

        enabled = [m for m, val in torque_state.items() if val != 0]
        disabled = [m for m, val in torque_state.items() if val == 0]
        if not enabled:
            print("[park] 机械臂当前已处于卸力矩状态（全部 torque=0），无需回折叠位。")
            return 0
        if disabled:
            raise RuntimeError(
                f"Motors with mixed torque state (disabled={disabled}); "
                "refusing to cold-enable torque in --park mode."
            )

        torque_active = True
        hold_current_position(robot)
        ok = return_to_folded(robot, hz=args.hz, speed_per_s=args.park_speed)
        if not ok:
            print("[park] 回折叠位未完成，保持力矩锁定。", file=sys.stderr)
            return 2
        if args.disable_torque_on_exit:
            disable_torque = True
        return 0
    finally:
        if robot is not None and getattr(robot, "bus", None) is not None and robot.bus.is_connected:
            if torque_active and not disable_torque:
                hold_current_position(robot)
            try:
                robot.bus.disconnect(disable_torque=disable_torque)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] robot bus disconnect error: {exc}", file=sys.stderr)
            print(f"[robot] disconnected (disable_torque={disable_torque})")


def run_relax_mode(args: argparse.Namespace) -> int:
    """Standalone --relax mode: double-confirm hand support and disable torque safely."""
    print("[mode] RELAX (manual hand-support torque release)")
    print(f"[calib] {CALIB_FILE}")
    print(f"[port]  {args.port}")
    robot = None
    disable_torque = False
    try:
        robot = build_follower(args.port)
        torque_state = connect_bus_readonly(robot)
        cur = read_state(robot)
        print(f"[state]  cur ={fmt_vec(cur)}  folded={is_folded(cur)}")

        if all(val == 0 for val in torque_state.values()):
            print("[relax] 机械臂当前已处于卸力矩状态（全部 torque=0）。")
            return 0

        if confirm_and_relax_prompt():
            disable_torque = True
        else:
            print("[relax] 已取消卸力矩，保持当前位置锁定。")
        return 0
    finally:
        if robot is not None and getattr(robot, "bus", None) is not None and robot.bus.is_connected:
            try:
                robot.bus.disconnect(disable_torque=disable_torque)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] robot bus disconnect error: {exc}", file=sys.stderr)
            print(f"[robot] disconnected (disable_torque={disable_torque})")


def parse_outcome_input(text: str) -> dict[str, Any] | None:
    """Parse '3', '1 偏左', '0 选错蜗牛', or '' (skip) into structured outcome dict."""
    s = text.strip()
    if not s or s.lower() in {"s", "skip"}:
        return None
    parts = s.split(None, 1)
    head = parts[0]
    note = parts[1].strip() if len(parts) > 1 else ""
    if head not in {"0", "1", "2", "3"}:
        raise ValueError("评分必须为 0 / 1 / 2 / 3（或直接回车跳过）")
    score = int(head)
    code, target_ok, grasp_ok, box_ok, label_zh = OUTCOME_LABELS[score]
    return {
        "score": score,
        "code": code,
        "label_zh": label_zh,
        "target_ok": target_ok,
        "grasp_ok": grasp_ok,
        "box_ok": box_ok,
        "note": note,
        "graded_at": datetime.now().isoformat(timespec="seconds"),
    }


def prompt_outcome_grade() -> dict[str, Any] | None:
    """Interactive 1-line grading prompt right after a trial finishes."""
    if not sys.stdin.isatty():
        return None
    while True:
        ans = safe_input(
            "结果评分 [3=入盒 / 2=抓起未入盒 / 1=选对未抓起 / 0=失败 / 回车=跳过] (可加备注如 '1 偏左'): "
        )
        if ans is None:
            return None
        try:
            outcome = parse_outcome_input(ans)
            if outcome is not None:
                note_s = f" | 备注: {outcome['note']}" if outcome["note"] else ""
                print(f"[grade] 已记录: {outcome['score']} ({outcome['label_zh']}){note_s}")
            else:
                print("[grade] 已跳过本次评分。")
            return outcome
        except ValueError as exc:
            print(f"[grade] {exc}")


def write_trial_metadata(
    run_dir: Path,
    out_root: Path,
    meta: dict[str, Any],
    *,
    append_ledger: bool = False,
) -> None:
    (run_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if append_ledger and meta.get("outcome") is not None:
        ledger_path = out_root / "eval_results.jsonl"
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(meta, ensure_ascii=False) + "\n")


def print_session_progress_table(records: list[dict[str, Any]]) -> None:
    graded = [r for r in records if isinstance(r.get("outcome"), dict)]
    if not graded:
        print("[summary] 本次会话尚无已评分试次。")
        return
    groups: dict[tuple[str, str, str, int], list[dict[str, Any]]] = {}
    model_totals: dict[str, list[dict[str, Any]]] = {}
    for rec in graded:
        m = str(rec.get("model_label") or rec.get("model_slot") or "unknown")
        t = str(rec.get("task_key") or "custom")
        lay = str(rec.get("layout") or "-")
        ex = int(rec.get("exec_steps") or 0)
        groups.setdefault((m, t, lay, ex), []).append(rec)
        model_totals.setdefault(m, []).append(rec)

    print("\n=== 本次会话实时对比汇总 ===")
    print(f"{'Model':<18} {'Task':<7} {'Lay':<6} {'Exec':>4} {'N':>3}  {'Target':>7} {'Grasp':>7} {'Box':>7}  {'AvgSec':>6}")
    print("-" * 74)
    for (m, t, lay, ex), items in sorted(groups.items()):
        n = len(items)
        t_ok = sum(1 for r in items if r["outcome"].get("target_ok"))
        g_ok = sum(1 for r in items if r["outcome"].get("grasp_ok"))
        b_ok = sum(1 for r in items if r["outcome"].get("box_ok"))
        avg_s = sum(float(r.get("duration_s") or 0.0) for r in items) / n
        print(
            f"{m:<18} {t:<7} {lay:<6} {ex:>4d} {n:>3d}  "
            f"{t_ok}/{n}({100*t_ok/n:3.0f}%) {g_ok}/{n}({100*g_ok/n:3.0f}%) {b_ok}/{n}({100*b_ok/n:3.0f}%)  {avg_s:5.1f}s"
        )
    print("-" * 74)
    for m, items in sorted(model_totals.items()):
        n = len(items)
        t_ok = sum(1 for r in items if r["outcome"].get("target_ok"))
        g_ok = sum(1 for r in items if r["outcome"].get("grasp_ok"))
        b_ok = sum(1 for r in items if r["outcome"].get("box_ok"))
        avg_s = sum(float(r.get("duration_s") or 0.0) for r in items) / n
        print(
            f"{m + ' [ALL]':<18} {'*':<7} {'*':<6} {'*':>4} {n:>3d}  "
            f"{t_ok}/{n}({100*t_ok/n:3.0f}%) {g_ok}/{n}({100*g_ok/n:3.0f}%) {b_ok}/{n}({100*b_ok/n:3.0f}%)  {avg_s:5.1f}s"
        )
    print()


def execute_move_trial(
    robot: Any,
    side_cam: Any,
    eye_cam: Any,
    *,
    run_dir: Path,
    url: str,
    model_slot: str | None,
    expected_ckpt: str | None,
    task_text: str,
    rounds: int,
    exec_steps: int,
    unfold_exec_steps: int | None,
    hz: float,
    max_rel: float,
    max_body_jump: float,
    max_start_lead: float,
    max_step_delta: float,
    max_track_lag: float,
    jpeg_quality: int,
    timeout: float,
    save_round_frames: bool,
) -> dict[str, Any]:
    """Execute one guarded closed-loop trial and return stats (SIGINT stops only this trial safely)."""
    log_path = run_dir / "events.jsonl"
    stop_requested = False
    prev_handler = signal.getsignal(signal.SIGINT)

    def _on_sigint(_sig: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print("\n[signal] Ctrl-C received; stopping trial safely after current read/write...", file=sys.stderr)

    signal.signal(signal.SIGINT, _on_sigint)
    dt = 1.0 / hz
    total_sent = 0
    rounds_done = 0
    exit_code = 0
    abort_reason: str | None = None
    infer_ms_list: list[float] = []
    rtt_ms_list: list[float] = []
    body_d0_list: list[float] = []
    verified_shas: set[str] = set()
    verified_backends: set[str] = set()
    t_trial_start = time.perf_counter()

    try:
        with log_path.open("w", encoding="utf-8") as lf:
            try:
                for rnd in range(rounds):
                    if stop_requested:
                        break
                    obs_state = read_state(robot)
                    round_exec = (
                        unfold_exec_steps
                        if unfold_exec_steps is not None and is_folded(obs_state)
                        else exec_steps
                    )
                    side_jpg = capture_jpeg_from_rgb_cam(side_cam, jpeg_quality)
                    eye_jpg = capture_jpeg_from_rgb_cam(eye_cam, jpeg_quality)
                    if rnd == 0 or save_round_frames:
                        (run_dir / f"round_{rnd:02d}_side.jpg").write_bytes(side_jpg)
                        (run_dir / f"round_{rnd:02d}_eye_in_hand.jpg").write_bytes(eye_jpg)

                    action, infer_ms, rtt_ms, rmeta = call_infer(
                        url,
                        side_jpg,
                        eye_jpg,
                        obs_state,
                        task_text,
                        timeout,
                        model_slot=model_slot,
                        expected_ckpt=expected_ckpt,
                        return_meta=True,
                    )
                    if rmeta.get("adapter_sha256"):
                        verified_shas.add(str(rmeta["adapter_sha256"]))
                    if rmeta.get("backend_url"):
                        verified_backends.add(str(rmeta["backend_url"]))
                    err = check_chunk_safety(
                        action, obs_state, round_exec, max_body_jump, max_start_lead, max_step_delta
                    )
                    if err is not None:
                        abort_reason = f"round={rnd} step=0: {err}"
                        msg = f"[ABORT round={rnd} step=0] {err}  state={fmt_vec(obs_state)} raw0={fmt_vec(action[0])}"
                        print(msg, file=sys.stderr)
                        lf.write(json.dumps({
                            "event": "abort",
                            "round": rnd,
                            "step": 0,
                            "reason": err,
                            "obs_state": obs_state.tolist(),
                            "raw_step": action[0].tolist(),
                        }) + "\n")
                        hold_current_position(robot)
                        exit_code = 2
                        break

                    max_body_d0 = float(np.max(np.abs(action[0, :5] - obs_state[:5])))
                    body_d0_list.append(max_body_d0)
                    if infer_ms is not None:
                        infer_ms_list.append(float(infer_ms))
                    rtt_ms_list.append(float(rtt_ms))

                    print(
                        f"[round {rnd + 1:02d}/{rounds:02d}] exec={round_exec:2d} "
                        f"infer={infer_ms if infer_ms is not None else -1:.0f}ms rtt={rtt_ms:.0f}ms "
                        f"max_body_d0={max_body_d0:.2f} "
                        f"state={fmt_vec(obs_state)} raw0={fmt_vec(action[0])}"
                    )
                    lf.write(json.dumps({
                        "event": "chunk",
                        "ts": time.time(),
                        "round": rnd,
                        "exec_steps": round_exec,
                        "infer_ms": infer_ms,
                        "rtt_ms": rtt_ms,
                        "verified_slot": rmeta.get("model_slot"),
                        "verified_backend_url": rmeta.get("backend_url"),
                        "verified_ckpt": rmeta.get("ckpt"),
                        "verified_adapter_sha256": rmeta.get("adapter_sha256"),
                        "slot_infer_count": rmeta.get("slot_infer_count"),
                        "obs_state": obs_state.tolist(),
                        "raw_action": action.tolist(),
                    }) + "\n")

                    aborted_mid_chunk = False
                    for step_idx in range(round_exec):
                        if stop_requested:
                            break
                        t_step = time.perf_counter()
                        cur_state = read_state(robot)
                        raw_step = action[step_idx]
                        err = check_tracking_lag(raw_step, cur_state, max_track_lag)
                        if err is not None:
                            abort_reason = f"round={rnd} step={step_idx}: {err}"
                            msg = f"[ABORT round={rnd} step={step_idx}] {err}"
                            print(msg, file=sys.stderr)
                            lf.write(json.dumps({
                                "event": "abort",
                                "round": rnd,
                                "step": step_idx,
                                "reason": err,
                                "cur_state": cur_state.tolist(),
                                "raw_step": raw_step.tolist(),
                            }) + "\n")
                            hold_current_position(robot)
                            exit_code = 2
                            aborted_mid_chunk = True
                            break

                        sent = clamp_action(raw_step, cur_state, max_rel)
                        action_dict = {k: float(v) for k, v in zip(STATE_KEYS, sent)}
                        robot.send_action(action_dict)
                        total_sent += 1

                        lf.write(json.dumps({
                            "event": "step",
                            "ts": time.time(),
                            "round": rnd,
                            "step": step_idx,
                            "cur_state": cur_state.tolist(),
                            "raw": raw_step.tolist(),
                            "sent": sent.tolist(),
                        }) + "\n")

                        remaining = dt - (time.perf_counter() - t_step)
                        if remaining > 0:
                            time.sleep(remaining)
                    rounds_done = rnd + 1
                    if aborted_mid_chunk:
                        break
            except urllib.error.URLError as exc:
                abort_reason = f"HTTP error: {exc}"
                print(f"[error] HTTP request failed during closed-loop run: {exc}", file=sys.stderr)
                hold_current_position(robot)
                exit_code = 1
            except RuntimeError as exc:
                abort_reason = f"Runtime verification error: {exc}"
                print(f"[ABORT] {exc}", file=sys.stderr)
                lf.write(json.dumps({"event": "abort", "round": rounds_done, "step": 0, "reason": str(exc)}) + "\n")
                hold_current_position(robot)
                exit_code = 2
    finally:
        signal.signal(signal.SIGINT, prev_handler)

    duration_s = round(time.perf_counter() - t_trial_start, 2)
    hold_current_position(robot)
    print(
        f"\n[done] total_sent={total_sent} steps in {duration_s:.1f}s (exit_code={exit_code}). "
        f"Logs saved to {log_path.resolve()}"
    )
    return {
        "total_sent": total_sent,
        "rounds_done": rounds_done,
        "exit_code": exit_code,
        "stop_requested": stop_requested,
        "clean_finish": exit_code == 0 and not stop_requested,
        "abort_reason": abort_reason,
        "duration_s": duration_s,
        "avg_infer_ms": round(sum(infer_ms_list) / len(infer_ms_list), 1) if infer_ms_list else None,
        "avg_rtt_ms": round(sum(rtt_ms_list) / len(rtt_ms_list), 1) if rtt_ms_list else None,
        "avg_max_body_d0": round(sum(body_d0_list) / len(body_d0_list), 2) if body_d0_list else None,
        "verified_adapter_sha256": sorted(verified_shas)[0] if len(verified_shas) == 1 else sorted(verified_shas),
        "verified_backend_url": sorted(verified_backends)[0] if len(verified_backends) == 1 else sorted(verified_backends),
    }


def make_trial_dir(
    out_dir: Path,
    *,
    model_label: str,
    task_key: str,
    layout: str,
    eval_tag: str,
    rounds: int,
) -> Path:
    parts = [datetime.now().strftime("%Y%m%d_%H%M%S"), "move"]
    if eval_tag:
        parts.append(sanitize_slug(eval_tag, 20))
    if model_label:
        parts.append(sanitize_slug(model_label, 20))
    parts.append(sanitize_slug(task_key, 12))
    if layout:
        parts.append(sanitize_slug(layout, 10))
    parts.append(f"r{rounds}")
    run_dir = out_dir / "_".join(parts)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def run_eval_session(
    robot: Any,
    side_cam: Any,
    eye_cam: Any,
    switcher: ModelSwitcher,
    args: argparse.Namespace,
) -> tuple[int, bool]:
    """Interactive continuous eval session: keep cameras open & arm torqued, switch model/task/layout in 1 key."""
    cur_task_key = args.task_key if args.task_key in TASKS else "custom"
    cur_custom_text: str | None = args.task_text.strip() if args.task_text else None
    cur_layout = args.layout or "std"
    cur_eval_tag = args.eval_tag or "core_ab"
    cur_rounds = args.rounds
    cur_exec_steps = args.exec_steps
    cur_unfold_exec = args.unfold_exec_steps
    session_records: list[dict[str, Any]] = []
    trial_num = 0
    last_exit_code = 0

    def active_task_text() -> str:
        if cur_custom_text:
            return cur_custom_text
        return TASKS[cur_task_key]

    while True:
        cur_state = read_state(robot)
        diff_ref = float(np.max(np.abs(cur_state - FOLDED_REF)))
        folded_ok = is_folded(cur_state) and (args.max_init_diff <= 0 or diff_ref <= args.max_init_diff)
        combo_graded = [
            r for r in session_records
            if isinstance(r.get("outcome"), dict)
            and r.get("model_label") == switcher.active_label
            and r.get("task_key") == cur_task_key
            and r.get("layout") == cur_layout
            and int(r.get("exec_steps") or 0) == cur_exec_steps
        ]
        combo_box = sum(1 for r in combo_graded if r["outcome"].get("box_ok"))
        total_graded = sum(1 for r in session_records if isinstance(r.get("outcome"), dict))

        print("\n" + "=" * 68)
        print(f"[SESSION] 下一轮配置 (#{trial_num + 1}) | 已评分 {total_graded} 次")
        print(f"  models : {switcher.describe_slots()}")
        print(f"  active : {switcher.active_label}  ({switcher.format_active_fingerprint()})")
        print(f"  ckpt   : {switcher.active_ckpt or 'n/a'}")
        print(f"  task   : {cur_task_key}  ({active_task_text()!r})")
        print(
            f"  params : layout={cur_layout} | exec_steps={cur_exec_steps} "
            f"(unfold={cur_unfold_exec if cur_unfold_exec is not None else 'off'}) | "
            f"rounds={cur_rounds} | tag={cur_eval_tag}"
        )
        print(f"  arm    : folded_ready={folded_ok} (max_diff_vs_ref={diff_ref:.2f})")
        print(
            f"  combo  : {switcher.active_label} / {cur_task_key} / {cur_layout} / exec={cur_exec_steps} "
            f"-> 已评 {len(combo_graded)} 次 (入盒 {combo_box}/{len(combo_graded)})"
        )
        print(
            "  指令: [回车/go] 开始本轮  [m [slot]] 切换模型  [v] 只读核验双模型切换差异  [t [bear|snail]] 切换目标\n"
            "        [l [std|swap|...]] 切换摆位  [e N] 改exec-steps  [u N|off] 改unfold  [r N] 改rounds  [txt ...] 自由指令\n"
            "        [tag ...] 改标签  [g 0..3 [备注]] 改上一轮评分  [f] 归折叠位  [s] 实时汇总表  [q] 保持力矩退出  [qoff] 归位卸力矩退出"
        )
        print("=" * 68)

        raw_cmd = safe_input("session> ")
        if raw_cmd is None:
            print("[session] 收到中断，保持当前力矩锁定并退出。")
            return last_exit_code, False

        cmd_str = raw_cmd.strip()
        parts = cmd_str.split(None, 1)
        head = parts[0].lower() if parts else ""
        arg = parts[1].strip() if len(parts) > 1 else ""

        if head in {"g", "grade"}:
            if not session_records:
                print("[grade] 还没有已执行的试次可修改。")
                continue
            try:
                new_outcome = parse_outcome_input(arg)
            except ValueError as exc:
                print(f"[grade] {exc}")
                continue
            last_rec = session_records[-1]
            last_rec["outcome"] = new_outcome
            last_dir = args.out_dir / str(last_rec["run_dir"])
            write_trial_metadata(last_dir, args.out_dir, last_rec, append_ledger=True)
            if new_outcome is None:
                print(f"[grade] 已清除上一轮 ({last_rec['run_dir']}) 的评分。")
            else:
                note_s = f" | 备注: {new_outcome['note']}" if new_outcome["note"] else ""
                print(f"[grade] 已更新上一轮 ({last_rec['run_dir']}): {new_outcome['score']} ({new_outcome['label_zh']}){note_s}")
            continue

        if head in {"q", "quit", "exit"}:
            if not is_folded(read_state(robot)):
                ans = safe_input("[session] 当前不在折叠位，退出前是否缓慢回折叠位？[Y/n]: ")
                if ans is not None and ans.strip().lower() in {"", "y", "yes", "f"}:
                    return_to_folded(robot, hz=args.hz, speed_per_s=args.park_speed)
            print_session_progress_table(session_records)
            return last_exit_code, False

        if head in {"qoff", "foff"}:
            ok = True
            if not is_folded(read_state(robot)):
                ok = return_to_folded(robot, hz=args.hz, speed_per_s=args.park_speed)
            print_session_progress_table(session_records)
            if ok:
                return last_exit_code, True
            print("[session] 回折叠位未完成，为防砸落拒绝自动卸力矩，保持锁定。", file=sys.stderr)
            return last_exit_code, False

        if head == "off":
            if confirm_and_relax_prompt():
                print_session_progress_table(session_records)
                return last_exit_code, True
            print("[session] 已取消卸力矩，继续会话。")
            continue

        if head == "f":
            return_to_folded(robot, hz=args.hz, speed_per_s=args.park_speed)
            continue

        if head == "s":
            print_session_progress_table(session_records)
            continue

        if head in {"v", "verify"}:
            try:
                cur_s = read_state(robot)
                s_jpg = capture_jpeg_from_rgb_cam(side_cam, args.jpeg_quality)
                e_jpg = capture_jpeg_from_rgb_cam(eye_cam, args.jpeg_quality)
                verify_model_slots_live(switcher, s_jpg, e_jpg, cur_s, active_task_text(), args.timeout)
            except Exception as exc:  # noqa: BLE001
                print(f"[verify] 核验失败: {exc}", file=sys.stderr)
            continue

        if head in {"m", "model", "switch"}:
            try:
                if switcher.mode == "single" and arg.startswith("http"):
                    switcher.probe_single_or_router(arg)
                else:
                    switcher.switch_to(arg or None)
                print(
                    f"[switch] 已确认切换 -> {switcher.active_label} ({switcher.format_active_fingerprint()})\n"
                    f"         ckpt={switcher.active_ckpt or 'n/a'}"
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[switch] 切换失败: {exc}", file=sys.stderr)
            continue

        if head in {"t", "task"}:
            if arg:
                low_arg = arg.lower()
                if low_arg in TASKS:
                    cur_task_key = low_arg
                    cur_custom_text = None
                else:
                    print(f"[session] 未知任务 {arg!r}，请用 bear / snail，或用 'txt <英文指令>' 自定义。")
                    continue
            else:
                cur_task_key = "snail" if cur_task_key == "bear" else "bear"
                cur_custom_text = None
            print(f"[session] 任务已切换 -> {cur_task_key}: {active_task_text()!r}")
            continue

        if head == "txt":
            if not arg or arg.lower() in {"reset", "clear"}:
                cur_custom_text = None
                if cur_task_key not in TASKS:
                    cur_task_key = "bear"
                print(f"[session] 已恢复默认任务指令 -> {cur_task_key}: {active_task_text()!r}")
            else:
                cur_custom_text = arg
                cur_task_key = "custom"
                print(f"[session] 已设置自定义指令 -> {cur_custom_text!r}")
            continue

        if head in {"l", "layout"}:
            if arg:
                cur_layout = sanitize_slug(arg, 16)
            else:
                cur_layout = "swap" if cur_layout == "std" else "std"
            print(f"[session] 摆位标签已切换 -> {cur_layout}")
            continue

        if head in {"e", "exec"}:
            try:
                val = int(arg)
                if not (1 <= val <= EXPECTED_CHUNK[0]):
                    raise ValueError
                cur_exec_steps = val
                print(f"[session] exec_steps -> {cur_exec_steps}")
            except ValueError:
                print(f"[session] 用法: e <1..{EXPECTED_CHUNK[0]}>")
            continue

        if head in {"u", "unfold"}:
            if arg.lower() in {"off", "none", "0"}:
                cur_unfold_exec = None
                print("[session] unfold_exec_steps -> DISABLED")
            else:
                try:
                    val = int(arg)
                    if not (1 <= val <= EXPECTED_CHUNK[0]):
                        raise ValueError
                    cur_unfold_exec = val
                    print(f"[session] unfold_exec_steps -> {cur_unfold_exec}")
                except ValueError:
                    print(f"[session] 用法: u <1..{EXPECTED_CHUNK[0]}> 或 u off")
            continue

        if head in {"r", "rounds"}:
            try:
                val = int(arg)
                if val < 1:
                    raise ValueError
                cur_rounds = val
                print(f"[session] rounds -> {cur_rounds}")
            except ValueError:
                print("[session] 用法: r <正整数>")
            continue

        if head == "tag":
            cur_eval_tag = sanitize_slug(arg, 24) if arg else "core_ab"
            print(f"[session] eval_tag -> {cur_eval_tag}")
            continue

        if head not in {"", "go", "run", "move"}:
            print(f"[session] 未识别指令 {cmd_str!r}，请直接回车开始或输入 m/t/l/e/r/f/s/q/qoff。")
            continue

        # --- Start next trial ---
        cur_state = read_state(robot)
        diff_ref = float(np.max(np.abs(cur_state - FOLDED_REF)))
        if args.max_init_diff > 0 and diff_ref > args.max_init_diff:
            print(
                f"[session] 拒绝起步：当前姿态偏离折叠参考 {diff_ref:.2f} > {args.max_init_diff:.2f}。"
                "请先输入 f 回到折叠位后再开始。",
                file=sys.stderr,
            )
            continue

        try:
            switcher.refresh_active()
        except Exception as exc:  # noqa: BLE001
            print(f"[session] 推理服务检查失败 ({switcher.active_url}): {exc}", file=sys.stderr)
            continue

        trial_num += 1
        task_text = active_task_text()
        run_dir = make_trial_dir(
            args.out_dir,
            model_label=switcher.active_label,
            task_key=cur_task_key,
            layout=cur_layout,
            eval_tag=cur_eval_tag,
            rounds=cur_rounds,
        )
        side_jpg = capture_jpeg_from_rgb_cam(side_cam, args.jpeg_quality)
        eye_jpg = capture_jpeg_from_rgb_cam(eye_cam, args.jpeg_quality)
        (run_dir / "init_side.jpg").write_bytes(side_jpg)
        (run_dir / "init_eye_in_hand.jpg").write_bytes(eye_jpg)
        print(
            f"\n[trial #{trial_num}] model={switcher.active_label} ({switcher.active_slot}) "
            f"task={cur_task_key} layout={cur_layout} exec={cur_exec_steps} rounds={cur_rounds}"
        )
        print(f"[logs]  {run_dir.resolve()}")

        stats = execute_move_trial(
            robot,
            side_cam,
            eye_cam,
            run_dir=run_dir,
            url=switcher.active_url,
            model_slot=switcher.request_model_slot,
            expected_ckpt=switcher.active_ckpt or None,
            task_text=task_text,
            rounds=cur_rounds,
            exec_steps=cur_exec_steps,
            unfold_exec_steps=cur_unfold_exec,
            hz=args.hz,
            max_rel=args.max_rel,
            max_body_jump=args.max_body_jump,
            max_start_lead=args.max_start_lead,
            max_step_delta=args.max_step_delta,
            max_track_lag=args.max_track_lag,
            jpeg_quality=args.jpeg_quality,
            timeout=args.timeout,
            save_round_frames=args.save_round_frames,
        )
        last_exit_code = int(stats["exit_code"])

        meta: dict[str, Any] = {
            "schema": "so101_pi05_eval_v1",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "run_dir": run_dir.name,
            "session_trial": trial_num,
            "url": switcher.active_url,
            "model_slot": switcher.active_slot,
            "model_label": switcher.active_label,
            "ckpt": switcher.active_ckpt,
            "adapter_sha256": switcher.active_sha256,
            "backend_url": switcher.active_backend_url,
            "task_key": cur_task_key,
            "task_text": task_text,
            "layout": cur_layout,
            "eval_tag": cur_eval_tag,
            "rounds": cur_rounds,
            "exec_steps": cur_exec_steps,
            "unfold_exec_steps": cur_unfold_exec,
            "hz": args.hz,
            "max_rel": args.max_rel,
            "init_state": cur_state.tolist(),
            **stats,
            "outcome": None,
        }
        write_trial_metadata(run_dir, args.out_dir, meta, append_ledger=False)

        # Post-trial park step
        if stats["clean_finish"] and args.return_folded:
            return_to_folded(robot, hz=args.hz, speed_per_s=args.park_speed)
        else:
            if stats["clean_finish"]:
                park_ans = safe_input("本轮结束（力矩已锁定）。[回车/f] 缓慢回折叠位  [n] 暂不归位  [off] 手托卸力矩退出: ")
                park_cmd = (park_ans or "").strip().lower()
                if park_ans is not None and park_cmd in {"", "f"}:
                    return_to_folded(robot, hz=args.hz, speed_per_s=args.park_speed)
                elif park_cmd == "off" and confirm_and_relax_prompt():
                    meta["outcome"] = prompt_outcome_grade()
                    write_trial_metadata(run_dir, args.out_dir, meta, append_ledger=True)
                    session_records.append(meta)
                    print_session_progress_table(session_records)
                    return last_exit_code, True
            else:
                park_ans = safe_input(
                    "本轮未正常走完（已原地锁定）。[f] 确认无碰撞后缓慢回折叠位  [回车] 保持锁定  [off] 手托卸力矩退出: "
                )
                park_cmd = (park_ans or "").strip().lower()
                if park_cmd == "f":
                    return_to_folded(robot, hz=args.hz, speed_per_s=args.park_speed)
                elif park_cmd == "off" and confirm_and_relax_prompt():
                    meta["outcome"] = prompt_outcome_grade()
                    write_trial_metadata(run_dir, args.out_dir, meta, append_ledger=True)
                    session_records.append(meta)
                    print_session_progress_table(session_records)
                    return last_exit_code, True

        meta["outcome"] = prompt_outcome_grade()
        write_trial_metadata(run_dir, args.out_dir, meta, append_ledger=True)
        session_records.append(meta)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SO-101 follower + pi0.5 HTTP safe test script")
    p.add_argument("--port", required=True, help="Follower serial port (e.g. /dev/cu.usbserial-14120). Unplug leader if unsure.")
    p.add_argument("--side-cam", type=int, default=None, help="OpenCV camera index for side view (required unless --park/--relax)")
    p.add_argument("--eye-cam", type=int, default=None, help="OpenCV camera index for eye_in_hand view (required unless --park/--relax)")
    p.add_argument("--url", default="http://127.0.0.1:6030", help="Inference HTTP base URL (supports standard serve_pi05 or pi05_ab_router)")
    p.add_argument(
        "--model-url",
        action="append",
        default=None,
        metavar="NAME=URL",
        help="Optional repeatable NAME=URL mappings for multi-port fast switching (e.g. --model-url v0=http://127.0.0.1:6030 --model-url v1_trueq=http://127.0.0.1:6031)",
    )
    p.add_argument(
        "--model-slot",
        default=None,
        help="Initial model slot name when using pi05_ab_router or --model-url (e.g. v0 or v1_trueq)",
    )
    p.add_argument("--task-key", choices=["bear", "snail", "both"], default="both", help="Task preset ('both' is read-only)")
    p.add_argument(
        "--task-text",
        default=None,
        help="Optional custom free-form task instruction string (overrides --task-key text, e.g. for L4 paraphrase tests)",
    )
    p.add_argument(
        "--layout",
        default="",
        help="Optional placement layout label saved to meta.json (e.g. std, swap, perturb)",
    )
    p.add_argument(
        "--eval-tag",
        default="",
        help="Optional experiment tag saved to meta.json and run folder name (e.g. core_ab, exec_ablation, L4_para)",
    )
    p.add_argument("--move", action="store_true", help="Enable closed-loop execution (default is read-only)")
    p.add_argument(
        "--session",
        action="store_true",
        help="Interactive continuous A/B eval session (requires --move): keeps cameras open and arm torqued for 1-key model/task/layout switching & grading",
    )
    p.add_argument(
        "--label-after-run",
        action="store_true",
        help="Prompt for 0..3 outcome score + note right after single --move run (always enabled in --session)",
    )
    p.add_argument(
        "--verify-switch",
        action="store_true",
        help="In read-only mode, run the exact same observation across every available model slot and print ckpt/sha256/action diff",
    )
    p.add_argument("--park", action="store_true", help="Standalone mode: smoothly return an already-torqued arm to folded pose (no cameras/server)")
    p.add_argument("--relax", action="store_true", help="Standalone mode: prompt to hold arm by hand, then disable torque on Enter (no cameras/server)")
    p.add_argument(
        "--return-folded",
        action="store_true",
        help="In --move mode, smoothly return to folded pose automatically after clean completion",
    )
    p.add_argument(
        "--park-speed",
        type=float,
        default=45.0,
        help="Max joint speed in normalized units/s during smooth return to folded pose (default 45.0, max 90.0)",
    )
    p.add_argument(
        "--no-exit-prompt",
        action="store_true",
        help="Disable interactive post-move [f/foff/off/Enter] menu",
    )
    p.add_argument("--rounds", type=int, default=5, help="Inference chunks in --move mode (start with 5, then 35)")
    p.add_argument("--exec-steps", type=int, default=15, help="Action steps executed per chunk (1..50)")
    p.add_argument(
        "--unfold-exec-steps",
        type=int,
        default=None,
        help="Optional longer exec_steps used only while arm is still folded (lift<=-96 and elbow>=94), e.g. 35",
    )
    p.add_argument("--hz", type=float, default=30.0, help="Control dispatch frequency in Hz")
    p.add_argument("--max-rel", type=float, default=0.0, help="Max per-step relative target change (0 disables relative clamp to match no-relative-limit data; max 100.0)")
    p.add_argument("--max-body-jump", type=float, default=20.0, help="Abort if raw body axis overshoots [-100, 100] by more than this (capped at 20.0)")
    p.add_argument("--max-start-lead", type=float, default=20.0, help="Abort if chunk-start |raw[0] - obs_state| on body axes exceeds this (default 20.0, capped at 150.0)")
    p.add_argument("--max-step-delta", type=float, default=15.0, help="Abort if consecutive raw body step jump inside chunk exceeds this (capped at 20.0)")
    p.add_argument("--max-track-lag", type=float, default=20.0, help="Abort if mid-chunk cumulative raw-vs-live lag on body axes exceeds this (default 20.0, capped at 150.0)")
    p.add_argument("--max-init-diff", type=float, default=15.0, help="Abort --move if start pose differs from folded ref by more than this (<=0 disables)")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--jpeg-quality", type=int, default=90)
    p.add_argument("--timeout", type=float, default=5.0, help="HTTP request timeout in seconds")
    p.add_argument("--out-dir", type=Path, default=Path("pi05_eval_logs"), help="Directory for preview images and JSONL logs")
    p.add_argument("--save-round-frames", action="store_true", help="Save side/eye JPEGs on every move round (round 0 is always saved)")
    p.add_argument(
        "--allow-cold-torque",
        action="store_true",
        help="Allow enabling torque on motors currently at Torque_Enable=0 after syncing Goal_Position=Present_Position",
    )
    p.add_argument(
        "--run-connect",
        action="store_true",
        help="Call robot.connect(calibrate=False) (runs configure() PID setup, which may briefly toggle torque). Requires --allow-cold-torque.",
    )
    p.add_argument(
        "--disable-torque-on-exit",
        action="store_true",
        help="Disable motor torque when exiting --move/--park (with --return-folded or --park, only after folded pose is verified)",
    )
    args = p.parse_args(argv)

    mode_count = sum(bool(flag) for flag in (args.move, args.park, args.relax))
    if mode_count > 1:
        p.error("--move, --park, and --relax are mutually exclusive")
    if not (args.park or args.relax):
        if args.side_cam is None or args.eye_cam is None:
            p.error("--side-cam and --eye-cam are required unless --park or --relax is set")
    if not (0.0 <= args.max_rel <= 100.0):
        p.error("--max-rel must be in [0, 100.0] (0 disables relative clamping)")
    if not (0.0 < args.max_body_jump <= 20.0):
        p.error("--max-body-jump must be in (0, 20.0]")
    if not (0.0 < args.max_start_lead <= 150.0):
        p.error("--max-start-lead must be in (0, 150.0]")
    if not (0.0 < args.max_step_delta <= 20.0):
        p.error("--max-step-delta must be in (0, 20.0]")
    if not (0.0 < args.max_track_lag <= 150.0):
        p.error("--max-track-lag must be in (0, 150.0]")
    if not (0.0 < args.park_speed <= 90.0):
        p.error("--park-speed must be in (0, 90.0]")
    if not (1 <= args.exec_steps <= EXPECTED_CHUNK[0]):
        p.error(f"--exec-steps must be in [1, {EXPECTED_CHUNK[0]}]")
    if args.unfold_exec_steps is not None and not (1 <= args.unfold_exec_steps <= EXPECTED_CHUNK[0]):
        p.error(f"--unfold-exec-steps must be in [1, {EXPECTED_CHUNK[0]}]")
    if args.hz <= 0:
        p.error("--hz must be > 0")
    if args.rounds < 1:
        p.error("--rounds must be >= 1")
    if args.session and not args.move:
        p.error("--session requires --move")
    has_custom_text = bool(args.task_text and args.task_text.strip())
    if args.move and args.task_key == "both" and not has_custom_text:
        p.error("--move requires --task-key bear, --task-key snail, or --task-text '...'")
    return args


def main() -> int:
    args = parse_args()
    if args.park:
        return run_park_mode(args)
    if args.relax:
        return run_relax_mode(args)

    custom_text = args.task_text.strip() if args.task_text and args.task_text.strip() else None
    effective_task_key = "custom" if (custom_text and args.task_key == "both") else args.task_key

    print(
        f"[mode] {'CLOSED-LOOP SESSION (--move --session)' if args.session else ('CLOSED-LOOP (--move)' if args.move else 'READ-ONLY (no torque write, no action)')}"
    )
    print(f"[calib] {CALIB_FILE}")
    print(f"[port]  {args.port}")

    switcher = ModelSwitcher(args.url, args.model_url, args.model_slot, args.timeout)
    print(f"[server] {switcher.active_url} -> {switcher.active_raw_body!r}")
    if len(switcher.slot_order) > 1:
        print(f"[models] {switcher.describe_slots()}")

    if args.session:
        run_dir = args.out_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_session_init"
        run_dir.mkdir(parents=True, exist_ok=True)
    elif args.move:
        run_dir = make_trial_dir(
            args.out_dir,
            model_label=switcher.active_label if (args.eval_tag or args.layout or args.model_url or args.model_slot) else "",
            task_key=effective_task_key,
            layout=args.layout,
            eval_tag=args.eval_tag,
            rounds=args.rounds,
        )
    else:
        run_dir = args.out_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_readonly"
        run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "events.jsonl"
    print(f"[logs]  {run_dir.resolve()}")

    robot = None
    side_cam = None
    eye_cam = None
    torque_engaged = False
    final_disable_torque = False
    try:
        robot = build_follower(args.port)
        torque_state = connect_bus_readonly(robot)

        init_state = read_state(robot)
        init_diff = init_state - FOLDED_REF
        max_init_diff = float(np.max(np.abs(init_diff)))
        print(f"[state]  init={fmt_vec(init_state)}")
        print(f"[state]  ref ={fmt_vec(FOLDED_REF)}  diff={fmt_vec(init_diff)}  max={max_init_diff:.2f}")

        side_cam = open_and_warmup_camera(args.side_cam, args.width, args.height, args.fps, "side")
        eye_cam = open_and_warmup_camera(args.eye_cam, args.width, args.height, args.fps, "eye_in_hand")

        # Save the exact JPEG bytes produced after single RGB->BGR conversion (no cv2.imshow on macOS).
        side_jpg = capture_jpeg_from_rgb_cam(side_cam, args.jpeg_quality)
        eye_jpg = capture_jpeg_from_rgb_cam(eye_cam, args.jpeg_quality)
        side_file = run_dir / "init_side.jpg"
        eye_file = run_dir / "init_eye_in_hand.jpg"
        side_file.write_bytes(side_jpg)
        eye_file.write_bytes(eye_jpg)
        print(f"[saved]  {side_file.name} ({len(side_jpg)} B), {eye_file.name} ({len(eye_jpg)} B)")

        if not args.move:
            if custom_text:
                items = [("custom", custom_text)]
            else:
                keys = ["bear", "snail"] if args.task_key == "both" else [args.task_key]
                items = [(k, TASKS[k]) for k in keys]
            if args.verify_switch or len(switcher.slot_order) > 1:
                verify_model_slots_live(switcher, side_jpg, eye_jpg, init_state, items[0][1], args.timeout)
            chunks: dict[str, np.ndarray] = {}
            with log_path.open("w", encoding="utf-8") as lf:
                for key, t_text in items:
                    action, infer_ms, rtt_ms = call_infer(
                        switcher.active_url,
                        side_jpg,
                        eye_jpg,
                        init_state,
                        t_text,
                        args.timeout,
                        model_slot=switcher.request_model_slot,
                        expected_ckpt=switcher.active_ckpt or None,
                    )
                    chunks[key] = action
                    rec = summarize_chunk(
                        key, t_text, init_state, action, infer_ms, rtt_ms,
                        args.max_rel, args.exec_steps, args.max_body_jump,
                    )
                    lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if "bear" in chunks and "snail" in chunks:
                delta = np.abs(chunks["bear"] - chunks["snail"])
                print(
                    f"\n[compare] bear vs snail: max|d_step0|={float(delta[0].max()):.2f}  "
                    f"max|d_chunk50|={float(delta.max()):.2f}"
                )
            print(f"\nRead-only check finished. Visually inspect {side_file} and {eye_file} (green snail must look green).")
            return 0

        if args.max_init_diff > 0 and max_init_diff > args.max_init_diff:
            raise RuntimeError(
                f"Initial pose deviates {max_init_diff:.2f} from folded ref (limit {args.max_init_diff:.2f}). "
                "Move arm to folded pose or override --max-init-diff explicitly."
            )

        disabled = [m for m, val in torque_state.items() if val == 0]
        if args.run_connect and not args.allow_cold_torque:
            raise RuntimeError("--run-connect may toggle torque inside configure(); pass --allow-cold-torque too.")
        if disabled and not args.allow_cold_torque:
            raise RuntimeError(
                f"Motors without torque enabled: {disabled}. "
                "Default --move only accepts an already-torqued follower handover (max_rel cannot limit "
                "initial torque-on). Either hand over from a held session, or pass --allow-cold-torque "
                "while the arm is resting folded with emergency power cut ready."
            )

        task_text = custom_text if custom_text else TASKS[args.task_key]
        unfold_desc = f", unfold_exec_steps={args.unfold_exec_steps}" if args.unfold_exec_steps is not None else ""
        if args.session:
            post_desc = (
                "continuous session (auto return-to-folded after clean trial)"
                if args.return_folded
                else "continuous session (prompt to fold + grade after each trial)"
            )
        elif args.return_folded:
            post_desc = (
                "auto return-to-folded -> disable torque"
                if args.disable_torque_on_exit
                else "auto return-to-folded -> keep torque"
            )
        elif args.no_exit_prompt:
            post_desc = "disable torque on exit" if args.disable_torque_on_exit else "hold pose (no prompt)"
        else:
            post_desc = "interactive menu [f / foff / off / Enter]"
        print(
            "\n--- CONFIRM CLOSED-LOOP RUN ---\n"
            f"  model:         {switcher.active_label} (slot={switcher.active_slot}, ckpt={switcher.active_ckpt or 'n/a'})\n"
            f"  task:          {task_text!r}\n"
            f"  torque:        {torque_state} (allow_cold={args.allow_cold_torque}, run_connect={args.run_connect})\n"
            f"  rounds:        {args.rounds}  (exec_steps={args.exec_steps}{unfold_desc} @ {args.hz:.1f} Hz)\n"
            f"  max_rel:       {'DISABLED (0 -> abs clamp only)' if args.max_rel <= 0 else f'{args.max_rel:.2f}'}\n"
            f"  abs_clamp:     [-100, 100]^5 x [0, 100]\n"
            f"  body_abort:    bound>{args.max_body_jump:.1f}, start_lead>{args.max_start_lead:.1f}, step_spike>{args.max_step_delta:.1f}, track_lag>{args.max_track_lag:.1f}\n"
            f"  post_move:     {post_desc}\n"
            f"  preview_imgs:  {side_file.resolve()}\n"
            f"                 {eye_file.resolve()}"
        )
        confirm = safe_input("  Keep hand near servo power cutoff. Type MOVE to start, anything else to abort: ")
        if confirm is None or confirm.strip() != "MOVE":
            print("Aborted by user before touching torque or sending any action.")
            return 0

        engage_move_torque(robot, torque_state, args.allow_cold_torque, args.run_connect)
        torque_engaged = True

        if args.session:
            exit_code, final_disable_torque = run_eval_session(robot, side_cam, eye_cam, switcher, args)
            return exit_code

        stats = execute_move_trial(
            robot,
            side_cam,
            eye_cam,
            run_dir=run_dir,
            url=switcher.active_url,
            model_slot=switcher.request_model_slot,
            expected_ckpt=switcher.active_ckpt or None,
            task_text=task_text,
            rounds=args.rounds,
            exec_steps=args.exec_steps,
            unfold_exec_steps=args.unfold_exec_steps,
            hz=args.hz,
            max_rel=args.max_rel,
            max_body_jump=args.max_body_jump,
            max_start_lead=args.max_start_lead,
            max_step_delta=args.max_step_delta,
            max_track_lag=args.max_track_lag,
            jpeg_quality=args.jpeg_quality,
            timeout=args.timeout,
            save_round_frames=args.save_round_frames,
        )
        meta: dict[str, Any] = {
            "schema": "so101_pi05_eval_v1",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "run_dir": run_dir.name,
            "url": switcher.active_url,
            "model_slot": switcher.active_slot,
            "model_label": switcher.active_label,
            "ckpt": switcher.active_ckpt,
            "adapter_sha256": switcher.active_sha256,
            "backend_url": switcher.active_backend_url,
            "task_key": effective_task_key,
            "task_text": task_text,
            "layout": args.layout,
            "eval_tag": args.eval_tag,
            "rounds": args.rounds,
            "exec_steps": args.exec_steps,
            "unfold_exec_steps": args.unfold_exec_steps,
            "hz": args.hz,
            "max_rel": args.max_rel,
            "init_state": init_state.tolist(),
            **stats,
            "outcome": None,
        }
        write_trial_metadata(run_dir, args.out_dir, meta, append_ledger=False)
        final_disable_torque = handle_post_move_exit(robot, args, clean_finish=bool(stats["clean_finish"]))
        if args.label_after_run:
            meta["outcome"] = prompt_outcome_grade()
            write_trial_metadata(run_dir, args.out_dir, meta, append_ledger=True)
        return int(stats["exit_code"])
    except urllib.error.URLError as exc:
        print(f"[error] HTTP request failed: {exc}", file=sys.stderr)
        return 1
    finally:
        for cam in (side_cam, eye_cam):
            if cam is not None:
                try:
                    cam.disconnect()
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] camera disconnect error: {exc}", file=sys.stderr)
        if robot is not None and getattr(robot, "bus", None) is not None and robot.bus.is_connected:
            disable_torque = bool(torque_engaged and final_disable_torque)
            if torque_engaged and not disable_torque:
                hold_current_position(robot)
            try:
                robot.bus.disconnect(disable_torque=disable_torque)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] robot bus disconnect error: {exc}", file=sys.stderr)
            print(f"[robot] disconnected (disable_torque={disable_torque})")


if __name__ == "__main__":
    raise SystemExit(main())
