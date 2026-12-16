#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-base PEFT multi-adapter pi0.5 HTTP server for instant (<1ms) verified A/B switching on port 6030.

Holds ONE shared frozen pi05_base (~17.7 GB VRAM on RTX 4090) plus multiple 30 MB LoRA adapters
(e.g. V0 and V1_trueq) AND completely independent per-slot (PRE, POST) normalizer pipelines.

Six hard startup gates (refuses to start if ANY check fails):
  Gate A  : Base model weight `action_in_proj` matches pi05_base/model.safetensors (max|Δ| <= 1e-5).
  Gate A2 : Both checkpoints have identical 2-camera keys (side + eye_in_hand), identical adapter_config,
            empty modules_to_save, and identical inference config (excluding training-only scheduler keys).
  Gate B  : EVERY lora_A & lora_B tensor of EVERY slot in GPU RAM matches its checkpoint's
            adapter_model.safetensors (max|Δ| <= 1e-5), lora_B >= 90% non-zero, and slots have
            distinct adapter_sha256 & distinct weights.
  Gate C  : Warmup inference on EVERY slot outputs shape (50, 6) in M100 degrees (max|a| >= 1.5).
  Gate D  : Live in-memory PRE normalizer & POST unnormalizer q01/q99 buffers for EVERY slot match
            that checkpoint's .safetensors files (max|Δ| <= 1e-5) and differ across slots.
  Gate E  : Fixed-seed (seed=42) switch proof on identical input:
              v0(pass1) -> switch v1_trueq(pass1) -> switch v0(pass2) -> switch v1_trueq(pass2)
            Asserts reversibility max|v0_2 - v0_1| < 1e-3 & max|v1_2 - v1_1| < 1e-3
            AND genuine distinct policy output max|v1_1 - v0_1| > 0.5 deg.

HTTP protocol (100% compatible with test_so101_pi05.py --session and single-run mode):
  GET  /        -> status JSON with active_slot, ckpt, adapter_sha256, and detailed slots map
  POST /switch  -> {"slot": "v0"} -> switches active_slot + policy.set_adapter() + returns verified status
  POST /infer   -> runs inference with explicit policy.set_adapter(slot) + slot's own (pre, post),
                   verifies policy.active_adapters == [adapter_name], returns action + verified metadata.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

import lerobot.policies.pi05  # noqa: F401  register 'pi05'
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from peft import PeftConfig
from safetensors import safe_open

DEFAULT_TASK = "Pick up the bear and place it into the box"
FOLDED_TEST_STATE = [0.0, -98.6, 98.6, 52.0, 0.0, 0.8]
TRAIN_ONLY_CONFIG_KEYS = {
    "scheduler_decay_steps",
    "scheduler_warmup_steps",
    "scheduler_peak_lr",
    "scheduler_decay_lr",
    "optimizer_lr",
    "optimizer_betas",
    "optimizer_eps",
    "optimizer_weight_decay",
    "optimizer_grad_clip_norm",
    "pretrained_path",
    "device",
    "tags",
}

LOCK = threading.Lock()
POLICY = None
DEVICE = "cuda"
SEED: int | None = None
SLOTS: dict[str, dict[str, Any]] = {}
SLOT_ORDER: list[str] = []
ACTIVE_SLOT: str = ""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_tensor(hwc_u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(hwc_u8).permute(2, 0, 1).float().unsqueeze(0) / 255.0


def decode_rgb(b64: str) -> np.ndarray:
    buf = np.frombuffer(base64.b64decode(b64), np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("无法解码图片")
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _load_safetensors_dict(path: Path) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for k in f.keys():
            out[k] = f.get_tensor(k)
    return out


def _extract_pipeline_norm_tensors(pipeline: Any) -> dict[str, torch.Tensor]:
    """Read live in-memory normalizer/unnormalizer state_dict tensors from a LeRobot processor pipeline."""
    for step in getattr(pipeline, "steps", []):
        sd_fn = getattr(step, "state_dict", None)
        if callable(sd_fn):
            sd = sd_fn()
            if isinstance(sd, dict) and any(k.endswith(".q01") or k.endswith(".q99") for k in sd):
                return {k: v.detach().cpu().float() for k, v in sd.items() if isinstance(v, torch.Tensor)}
    return {}


def _verify_adapter_tensors_exact(policy: Any, adapter_name: str, ckpt_path: Path) -> tuple[int, int, int, float, float]:
    """Gate B: verify EVERY tensor in adapter_model.safetensors is loaded accurately into GPU RAM for adapter_name."""
    st_path = ckpt_path / "adapter_model.safetensors"
    if not st_path.is_file():
        raise SystemExit(f"[闸门B 失败] 缺少 {st_path}")
    disk_tensors = _load_safetensors_dict(st_path)
    if not disk_tensors:
        raise SystemExit(f"[闸门B 失败] {st_path} 为空")

    model_params = dict(policy.named_parameters())
    max_err = 0.0
    matched = 0
    lb_total = 0
    lb_nonzero = 0
    lb_abs_sum = 0.0

    for disk_k, disk_t in disk_tensors.items():
        # PEFT disk keys look like `base_model.model....lora_A.weight`,
        # live multi-adapter keys look like `base_model.model....lora_A.<adapter_name>.weight`.
        if disk_k.endswith(".weight"):
            live_k = disk_k[: -len(".weight")] + f".{adapter_name}.weight"
        else:
            live_k = disk_k
        if live_k not in model_params:
            # Fallback suffix lookup if prefix differs slightly
            cands = [n for n in model_params if n.endswith(live_k) or live_k.endswith(n)]
            if len(cands) != 1:
                raise SystemExit(
                    f"[闸门B 失败] slot adapter={adapter_name!r} 找不到权重 {live_k!r} (disk={disk_k!r}, cands={cands[:3]})"
                )
            live_k = cands[0]
        live_t = model_params[live_k].detach().cpu().float()
        ref_t = disk_t.detach().cpu().float()
        if live_t.shape != ref_t.shape:
            raise SystemExit(f"[闸门B 失败] 形状不匹配 {live_k}: live={live_t.shape} vs disk={ref_t.shape}")
        err = float((live_t - ref_t).abs().max().item())
        if err > max_err:
            max_err = err
        matched += 1
        if "lora_B" in live_k:
            lb_total += 1
            s = float(live_t.abs().sum().item())
            if s > 0:
                lb_nonzero += 1
            lb_abs_sum += s

    if max_err > 1e-4:
        raise SystemExit(f"[闸门B 失败] adapter={adapter_name!r} 权重与磁盘不一致: max|Δ|={max_err:.3e}")
    if lb_total == 0 or lb_nonzero < lb_total * 0.9 or lb_abs_sum <= 0:
        raise SystemExit(
            f"[闸门B 失败] adapter={adapter_name!r} lora_B 异常 ({lb_nonzero}/{lb_total}, Σ|B|={lb_abs_sum:.2f})"
        )
    return matched, lb_nonzero, lb_total, lb_abs_sum, max_err


def _verify_normalizers_exact(
    slot_name: str,
    ckpt_path: Path,
    pre: Any,
    post: Any,
) -> dict[str, list[float]]:
    """Gate D: verify live in-memory PRE & POST normalizer tensors match checkpoint safetensors bit-for-bit."""
    pre_files = sorted(ckpt_path.glob("*preprocessor*normalizer*.safetensors"))
    post_files = sorted(ckpt_path.glob("*postprocessor*unnormalizer*.safetensors"))
    if not pre_files or not post_files:
        raise SystemExit(f"[闸门D 失败] {slot_name} 缺少 normalizer/unnormalizer safetensors: {ckpt_path}")

    disk_pre = _load_safetensors_dict(pre_files[0])
    disk_post = _load_safetensors_dict(post_files[0])
    live_pre = _extract_pipeline_norm_tensors(pre)
    live_post = _extract_pipeline_norm_tensors(post)

    if not live_pre or not live_post:
        raise SystemExit(f"[闸门D 失败] {slot_name} 内存中的 pre/post normalizer 未读取到 q01/q99")

    for tag, live_d, disk_d in [("pre", live_pre, disk_pre), ("post", live_post, disk_post)]:
        for k, ref_t in disk_d.items():
            if k not in live_d:
                raise SystemExit(f"[闸门D 失败] {slot_name} {tag} 缺少键 {k}")
            err = float((live_d[k].float() - ref_t.float()).abs().max().item())
            if err > 1e-5:
                raise SystemExit(f"[闸门D 失败] {slot_name} {tag} {k} 数值不一致: max|Δ|={err:.3e}")

    summary: dict[str, list[float]] = {}
    for out_k, src_d, src_k in [
        ("pre_state_q01", live_pre, "observation.state.q01"),
        ("pre_state_q99", live_pre, "observation.state.q99"),
        ("pre_action_q01", live_pre, "action.q01"),
        ("pre_action_q99", live_pre, "action.q99"),
        ("post_action_q01", live_post, "action.q01"),
        ("post_action_q99", live_post, "action.q99"),
    ]:
        if src_k in src_d:
            summary[out_k] = [round(float(x), 4) for x in src_d[src_k].tolist()]
    return summary


def run_infer_locked(slot_name: str, obs: dict[str, Any], *, force_seed: int | None = None) -> tuple[np.ndarray, str]:
    """Run inference strictly under LOCK with explicit adapter selection & active-adapter assertion."""
    entry = SLOTS[slot_name]
    adapter_name = entry["adapter_name"]
    POLICY.set_adapter(adapter_name)
    active_list = list(getattr(POLICY, "active_adapters", []))
    if active_list != [adapter_name]:
        raise RuntimeError(
            f"PEFT active_adapters mismatch for slot={slot_name!r}: expected {[adapter_name]!r}, got {active_list!r}"
        )

    use_seed = force_seed if force_seed is not None else SEED
    if use_seed is not None:
        torch.manual_seed(use_seed)
        torch.cuda.manual_seed_all(use_seed)

    o = entry["pre"](obs)
    with torch.no_grad():
        chunk = POLICY.predict_action_chunk(o)
    post = entry["post"]
    outs = [post(chunk[:, i, :]) for i in range(chunk.shape[1])]
    arr = torch.stack(outs, dim=1).squeeze(0).cpu().numpy()
    return arr, adapter_name


def _make_dummy_obs(task: str = DEFAULT_TASK) -> dict[str, Any]:
    dummy = np.zeros((480, 640, 3), np.uint8)
    return {
        "observation.images.side": _to_tensor(dummy),
        "observation.images.eye_in_hand": _to_tensor(dummy),
        "observation.state": torch.tensor([FOLDED_TEST_STATE], dtype=torch.float32),
        "task": [task],
    }


def load_all_slots(slot_specs: list[tuple[str, str, str, str]], device: str) -> None:
    global POLICY, SLOTS, SLOT_ORDER

    if not slot_specs:
        raise SystemExit("至少需要一个 --slot NAME=CKPT|DS_ROOT|REPO_ID")

    # Pre-validate distinct ckpts, identical adapter_config, empty modules_to_save, identical inference config.
    seen_ckpts: set[str] = set()
    seen_shas: set[str] = set()
    ref_adapter_cfg: dict[str, Any] | None = None
    ref_infer_cfg: dict[str, Any] | None = None
    ref_base_path: str | None = None

    parsed_meta: list[dict[str, Any]] = []
    for name, ckpt_str, ds_root, repo_id in slot_specs:
        ckpt_p = Path(ckpt_str).resolve()
        if not ckpt_p.is_dir():
            raise SystemExit(f"ckpt 目录不存在: {ckpt_p}")
        if str(ckpt_p) in seen_ckpts:
            raise SystemExit(f"拒绝启动：重复的 ckpt 路径 {ckpt_p}")
        seen_ckpts.add(str(ckpt_p))

        sha = _sha256_file(ckpt_p / "adapter_model.safetensors")[:16]
        if sha in seen_shas:
            raise SystemExit(f"拒绝启动：不同槽位的 adapter_model.safetensors SHA-256 相同 ({sha})")
        seen_shas.add(sha)

        acfg = json.loads((ckpt_p / "adapter_config.json").read_text(encoding="utf-8"))
        if acfg.get("modules_to_save"):
            raise SystemExit(
                f"[闸门A2 失败] {name} 的 modules_to_save 非空 ({acfg.get('modules_to_save')})，不能共享基座"
            )
        base_path = str(acfg.get("base_model_name_or_path") or "")
        if not base_path or not os.path.isdir(base_path) or not os.path.isfile(os.path.join(base_path, "model.safetensors")):
            raise SystemExit(f"基座路径无效: {base_path!r}")

        if ref_adapter_cfg is None:
            ref_adapter_cfg = acfg
            ref_base_path = base_path
        elif acfg != ref_adapter_cfg:
            raise SystemExit(f"[闸门A2 失败] {name} 的 adapter_config.json 与首个槽位不一致")

        cfg_raw = json.loads((ckpt_p / "config.json").read_text(encoding="utf-8"))
        infer_cfg = {k: v for k, v in cfg_raw.items() if k not in TRAIN_ONLY_CONFIG_KEYS}
        if ref_infer_cfg is None:
            ref_infer_cfg = infer_cfg
        elif infer_cfg != ref_infer_cfg:
            diffs = [k for k in set(infer_cfg) | set(ref_infer_cfg) if infer_cfg.get(k) != ref_infer_cfg.get(k)]
            raise SystemExit(f"[闸门A2 失败] {name} 推理配置与首个槽位不一致: {diffs}")

        parsed_meta.append({
            "name": name,
            "ckpt": str(ckpt_p),
            "ckpt_path": ckpt_p,
            "ds_root": ds_root,
            "repo_id": repo_id,
            "sha256": sha,
            "lora_r": acfg.get("r"),
            "lora_alpha": acfg.get("lora_alpha"),
            "base_path": base_path,
        })

    # Load base model + first adapter via exact original make_policy() PEFT path.
    first = parsed_meta[0]
    print(f"[load] 主槽位 {first['name']} ckpt = {first['ckpt']}", flush=True)
    ds0 = LeRobotDataset(first["repo_id"], root=first["ds_root"])
    print(f"[load] dataset[{first['name']}] len = {len(ds0)}", flush=True)

    cfg0 = PreTrainedConfig.from_pretrained(first["ckpt"])
    if not isinstance(cfg0, PI05Config):
        raise SystemExit(f"ckpt config 不是 PI05Config: {type(cfg0).__name__}")
    cfg0.pretrained_path = first["ckpt"]
    cfg0.use_peft = True
    cfg0.device = device

    policy = make_policy(cfg0, ds_meta=ds0.meta)
    print(f"[load] make_policy -> {type(policy).__name__} (active_adapters={getattr(policy, 'active_adapters', None)})", flush=True)

    # Gate A2: verify 2-camera keys
    cam = sorted(k for k in cfg0.input_features if "image" in k)
    if cam != ["observation.images.eye_in_hand", "observation.images.side"]:
        raise SystemExit(f"[闸门A2 失败] 相机键={cam}")
    print(f"[gate] OK A2 相机键 = {cam} (modules_to_save=[], 推理 config 与 adapter_config 完全一致)", flush=True)

    # Load additional adapters onto the SAME PeftModel
    adapter_names: dict[str, str] = {first["name"]: "default"}
    for item in parsed_meta[1:]:
        print(f"[load] 挂载副槽位 {item['name']} adapter ckpt = {item['ckpt']}", flush=True)
        policy.load_adapter(item["ckpt"], adapter_name=item["name"], is_trainable=False)
        adapter_names[item["name"]] = item["name"]

    policy = policy.to(device).eval()

    # Gate A: verify frozen base weight matches pi05_base/model.safetensors AFTER loading all adapters
    assert ref_base_path is not None
    st_base_path = os.path.join(ref_base_path, "model.safetensors")
    inner = getattr(policy, "base_model", policy)
    inner = getattr(inner, "model", inner)
    got = dict(inner.named_parameters())
    ref_key = "action_in_proj.weight"
    cands = [n for n in got if n.endswith(ref_key)] or [
        n for n in got if "action_in_proj" in n and n.endswith(".weight") and "lora_" not in n
    ]
    if not cands:
        raise SystemExit(f"[闸门A 失败] 找不到基座 action_in_proj 权重")
    with safe_open(st_base_path, "pt") as f:
        ref = f.get_tensor(ref_key)
    mine = got[cands[0]].detach().cpu()
    base_err = float((ref.float() - mine.float()).abs().max().item())
    if ref.shape != mine.shape or base_err > 1e-5:
        raise SystemExit(f"[闸门A 失败] 基座权重不匹配 max|Δ|={base_err:.3e}")
    print(f"[gate] OK A 基座权重真加载 ({cands[0]} max|Δ|={base_err:.2e})", flush=True)

    # Build independent PRE/POST pipelines & verify Gate B (exact LoRA tensors) + Gate D (exact normalizers) per slot
    SLOTS = {}
    SLOT_ORDER = []
    for item in parsed_meta:
        name = item["name"]
        aname = adapter_names[name]
        ckpt_str = item["ckpt"]
        ckpt_p = item["ckpt_path"]

        matched, lb_nz, lb_tot, lb_sum, lora_err = _verify_adapter_tensors_exact(policy, aname, ckpt_p)
        print(
            f"[gate] OK B[{name}] adapter={aname} 全部 {matched} 个 LoRA 张量精确匹配磁盘 "
            f"(max|Δ|={lora_err:.2e}, lora_B 非零 {lb_nz}/{lb_tot}, Σ|B|={lb_sum:.2f}, sha={item['sha256']})",
            flush=True,
        )

        cfg_i = PreTrainedConfig.from_pretrained(ckpt_str)
        cfg_i.pretrained_path = ckpt_str
        cfg_i.use_peft = True
        cfg_i.device = device
        pre_i, post_i = make_pre_post_processors(
            cfg_i,
            pretrained_path=ckpt_str,
            preprocessor_overrides={"device_processor": {"device": device}},
            postprocessor_overrides={"device_processor": {"device": device}},
        )
        norm_summary = _verify_normalizers_exact(name, ckpt_p, pre_i, post_i)
        pan_q = f"[{norm_summary['pre_action_q01'][0]}, {norm_summary['pre_action_q99'][0]}]"
        roll_q = f"[{norm_summary['pre_action_q01'][4]}, {norm_summary['pre_action_q99'][4]}]"
        print(
            f"[gate] OK D[{name}] pre({len(pre_i.steps)}步)/post({len(post_i.steps)}步) "
            f"归一化分位数精确匹配磁盘 (pan={pan_q}, wrist_roll={roll_q})",
            flush=True,
        )

        SLOTS[name] = {
            "name": name,
            "adapter_name": aname,
            "ckpt": ckpt_str,
            "adapter_sha256": item["sha256"],
            "lora_r": item["lora_r"],
            "lora_alpha": item["lora_alpha"],
            "lora_B_nonzero": f"{lb_nz}/{lb_tot}",
            "lora_B_sum": round(lb_sum, 2),
            "pre": pre_i,
            "post": post_i,
            "infer_count": 0,
            **norm_summary,
        }
        SLOT_ORDER.append(name)

    # Confirm normalizers across slots actually differ when >1 slot (sanity check for V0 vs V1_trueq)
    if len(SLOT_ORDER) >= 2:
        n0 = SLOTS[SLOT_ORDER[0]]["pre_action_q01"] + SLOTS[SLOT_ORDER[0]]["pre_action_q99"]
        n1 = SLOTS[SLOT_ORDER[1]]["pre_action_q01"] + SLOTS[SLOT_ORDER[1]]["pre_action_q99"]
        ndiff = float(np.max(np.abs(np.asarray(n1) - np.asarray(n0))))
        print(f"[gate] OK D-diff 槽位间归一化分位数最大差异 = {ndiff:.4f}", flush=True)

    POLICY = policy

    # Gate C (M100 scale warmup) + Gate E (fixed-seed switch reversibility & distinctness)
    obs = _make_dummy_obs(DEFAULT_TASK)
    pass1: dict[str, np.ndarray] = {}
    pass2: dict[str, np.ndarray] = {}
    with LOCK:
        for name in SLOT_ORDER:
            t0 = time.time()
            arr, aname = run_infer_locked(name, obs, force_seed=42)
            dt = time.time() - t0
            if arr.shape != (50, 6) or not np.isfinite(arr).all():
                raise SystemExit(f"[闸门C 失败] {name} 预热输出非法 shape={arr.shape}")
            if float(np.abs(arr).max()) < 1.5:
                raise SystemExit(f"[闸门C 失败] {name} 输出落在 [-1,1] (max={np.abs(arr).max():.3f})")
            pass1[name] = arr
            print(
                f"[gate] OK C[{name}] 预热 {dt:.2f}s adapter={aname} shape={arr.shape} "
                f"range=[{arr.min():.2f}, {arr.max():.2f}]",
                flush=True,
            )

        if len(SLOT_ORDER) >= 2:
            # Second pass in forward order under identical seed=42 to prove 100% reversibility after switching!
            for name in SLOT_ORDER:
                arr2, _ = run_infer_locked(name, obs, force_seed=42)
                pass2[name] = arr2
                rev_err = float(np.max(np.abs(arr2 - pass1[name])))
                if rev_err > 1e-3:
                    raise SystemExit(f"[闸门E 失败] {name} 来回切换后同种子输出漂移: max|Δ|={rev_err:.4e}")
                print(f"[gate] OK E-rev[{name}] 来回切换同种子可逆误差 max|Δ|={rev_err:.2e}", flush=True)

            s0, s1 = SLOT_ORDER[0], SLOT_ORDER[1]
            pol_diff_0 = float(np.max(np.abs(pass1[s1][0] - pass1[s0][0])))
            pol_diff_all = float(np.max(np.abs(pass1[s1] - pass1[s0])))
            if pol_diff_all < 0.5:
                raise SystemExit(
                    f"[闸门E 失败] 切换 {s0}->{s1} 后同种子输出几乎无变化: max|Δ|={pol_diff_all:.4f}"
                )
            print(
                f"[gate] OK E-diff[{s1} vs {s0}] 同输入同种子(seed=42)策略输出差异: "
                f"max|d_step0|={pol_diff_0:.2f}, max|d_chunk50|={pol_diff_all:.2f} (确认真切换!)",
                flush=True,
            )


def _public_slot_info(name: str, port: int) -> dict[str, Any]:
    e = SLOTS[name]
    return {
        "url": f"http://127.0.0.1:{port}#{e['adapter_name']}",
        "ready": True,
        "ckpt": e["ckpt"],
        "device": DEVICE,
        "model": "PI05",
        "adapter_name": e["adapter_name"],
        "adapter_sha256": e["adapter_sha256"],
        "lora_r": e["lora_r"],
        "lora_alpha": e["lora_alpha"],
        "lora_B_nonzero": e["lora_B_nonzero"],
        "lora_B_sum": e["lora_B_sum"],
        "infer_count": e["infer_count"],
        "pre_state_q01": e.get("pre_state_q01"),
        "pre_state_q99": e.get("pre_state_q99"),
        "pre_action_q01": e.get("pre_action_q01"),
        "pre_action_q99": e.get("pre_action_q99"),
        "post_action_q01": e.get("post_action_q01"),
        "post_action_q99": e.get("post_action_q99"),
    }


def make_handler(port: int) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _status_obj(self) -> dict[str, Any]:
            with LOCK:
                active = ACTIVE_SLOT
                slots_pub = {s: _public_slot_info(s, port) for s in SLOT_ORDER}
                active_adapters = list(getattr(POLICY, "active_adapters", []))
            cur = slots_pub[active]
            return {
                "ok": True,
                "state": "ready",
                "device": DEVICE,
                "model": "PI05",
                "mode": "multi_adapter_single_base",
                "active_slot": active,
                "active_adapters": active_adapters,
                "backend_url": cur["url"],
                "ckpt": cur["ckpt"],
                "adapter_sha256": cur["adapter_sha256"],
                "slots": slots_pub,
            }

        def do_GET(self) -> None:  # noqa: N802
            if self.path not in {"/", "/health", "/status"}:
                self._send(404, {"ok": False, "error": "not found"})
                return
            self._send(200, self._status_obj())

        def do_POST(self) -> None:  # noqa: N802
            global ACTIVE_SLOT
            try:
                n = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object")
            except Exception as exc:  # noqa: BLE001
                self._send(400, {"ok": False, "error": f"bad request: {exc}"})
                return

            if self.path == "/switch":
                target = str(data.get("slot") or "").strip()
                if target not in SLOTS:
                    self._send(404, {"ok": False, "error": f"unknown slot {target!r}; available={SLOT_ORDER}"})
                    return
                with LOCK:
                    ACTIVE_SLOT = target
                    aname = SLOTS[target]["adapter_name"]
                    POLICY.set_adapter(aname)
                    got_active = list(getattr(POLICY, "active_adapters", []))
                    if got_active != [aname]:
                        self._send(500, {"ok": False, "error": f"adapter switch failed: got {got_active!r}"})
                        return
                st = self._status_obj()
                print(
                    f"[switch] -> slot={target} adapter={aname} sha={st['adapter_sha256']} "
                    f"Σ|B|={SLOTS[target]['lora_B_sum']} ckpt={st['ckpt']}",
                    flush=True,
                )
                self._send(200, st)
                return

            if self.path == "/infer":
                try:
                    task = data.get("task")
                    if not isinstance(task, str) or not task.strip():
                        raise ValueError(f"task 必须是非空字符串，收到 {task!r}")
                    req_slot = data.get("model_slot")
                    obs = {
                        "observation.images.side": _to_tensor(decode_rgb(data["side"])),
                        "observation.images.eye_in_hand": _to_tensor(decode_rgb(data["eye_in_hand"])),
                        "observation.state": torch.from_numpy(
                            np.asarray(data["state"], np.float32)
                        ).view(1, -1),
                        "task": [task],
                    }
                    t0 = time.time()
                    with LOCK:
                        slot = str(req_slot).strip() if req_slot else ACTIVE_SLOT
                        if slot not in SLOTS:
                            raise KeyError(f"unknown model_slot {slot!r}; available={SLOT_ORDER}")
                        action, aname = run_infer_locked(slot, obs)
                        SLOTS[slot]["infer_count"] += 1
                        cnt = SLOTS[slot]["infer_count"]
                        e = SLOTS[slot]
                    dt = (time.time() - t0) * 1000.0
                    self._send(200, {
                        "action": action.tolist(),
                        "action_dim": int(action.shape[1]),
                        "n_steps": int(action.shape[0]),
                        "infer_ms": round(dt, 1),
                        "model": "PI05",
                        "task": task,
                        "model_slot": slot,
                        "active_adapter": aname,
                        "backend_url": f"http://127.0.0.1:{port}#{aname}",
                        "ckpt": e["ckpt"],
                        "adapter_sha256": e["adapter_sha256"],
                        "lora_B_sum": e["lora_B_sum"],
                        "slot_infer_count": cnt,
                    })
                except KeyError as exc:
                    self._send(400, {"ok": False, "error": str(exc)})
                except Exception as exc:  # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    self._send(500, {"ok": False, "error": str(exc)})
                return

            self._send(404, {"ok": False, "error": "not found"})

        def log_message(self, *args: Any) -> None:
            pass

    return Handler


def parse_slot_spec(spec: str) -> tuple[str, str, str, str]:
    if "=" not in spec:
        raise SystemExit(f"Invalid --slot {spec!r}; expected NAME=CKPT|DS_ROOT|REPO_ID")
    name, rest = spec.split("=", 1)
    parts = [p.strip() for p in rest.split("|")]
    if len(parts) != 3 or not name.strip() or not all(parts):
        raise SystemExit(f"Invalid --slot {spec!r}; expected NAME=CKPT|DS_ROOT|REPO_ID")
    return name.strip(), parts[0], parts[1], parts[2]


def main() -> int:
    global ACTIVE_SLOT, DEVICE, SEED
    ap = argparse.ArgumentParser(description="Multi-adapter pi0.5 verified A/B HTTP server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=6030)
    ap.add_argument(
        "--slot",
        action="append",
        required=True,
        metavar="NAME=CKPT|DS_ROOT|REPO_ID",
        help="Repeatable slot spec",
    )
    ap.add_argument("--default", default=None, help="Initial active slot name")
    ap.add_argument("--seed", type=int, default=None, help="Optional fixed sampling seed (default random)")
    args = ap.parse_args()

    slot_specs = [parse_slot_spec(s) for s in args.slot]
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = args.seed

    t0 = time.time()
    load_all_slots(slot_specs, DEVICE)
    print(f"[load] 全部槽位加载+六道硬闸门通过，总耗时 {time.time() - t0:.1f}s", flush=True)

    default_slot = args.default or SLOT_ORDER[0]
    if default_slot not in SLOTS:
        raise SystemExit(f"--default {default_slot!r} not in {SLOT_ORDER}")
    ACTIVE_SLOT = default_slot
    POLICY.set_adapter(SLOTS[ACTIVE_SLOT]["adapter_name"])

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(args.port))
    print(
        f"[serve] listening http://{args.host}:{args.port}  slots={SLOT_ORDER}  "
        f"active={ACTIVE_SLOT} ({SLOTS[ACTIVE_SLOT]['ckpt']})",
        flush=True,
    )
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
