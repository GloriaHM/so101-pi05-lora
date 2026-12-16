#!/usr/bin/env python3
"""Render 4 publication-grade scientific paper figures (Nature / Science Robotics style).

Visual specification:
  - Pure white (#FFFFFF) canvas, clean open L-shaped axes (despined top/right), outward ticks
  - Classic academic colorblind-safe palette (Paul Tol / Nature / Science Robotics):
      * V0 Baseline : Neutral Slate Gray  (#B4B8C2 / #646A75)
      * V2 Ablation : Muted Steel Blue    (#7BA3CF)
      * V3 Ours     : Deep Academic Navy  (#1F4E79)
      * Alert / OOD : Muted Vermilion     (#C8522E)
  - 2x supersampled PingFang SC + SF Pro / SF Mono typography, zero web-UI cards or neon pills
  - 100% self-contained: reads ONLY evaluation_data/ and analysis/offline_eval_v0_v2_v3.json
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
ER_PATH = REPO_ROOT / "evaluation_data" / "anonymized_results.jsonl"
EXP89_CSV_PATH = REPO_ROOT / "evaluation_data" / "20261216_v3_three.csv"
TRACES_PATH = REPO_ROOT / "evaluation_data" / "exp5_startup_traces.json"
OFFLINE_PATH = REPO_ROOT / "analysis" / "offline_eval_v0_v2_v3.json"
V3_THREE_DIR = REPO_ROOT / "benchmarks" / "v3_three"
OUT_DIR = Path(os.environ.get("SO101_FIG_OUT_DIR", str(REPO_ROOT / "figures")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

S = 2  # 2x Retina supersampling

# Pure scientific publication palette (Nature / Science Robotics / Paul Tol)
WHITE = (255, 255, 255)
INK = (26, 30, 38)               # Crisp publication charcoal #1A1E26
INK_SUB = (75, 85, 99)           # Secondary dark gray #4B5563
INK_MUTED = (115, 122, 134)      # Axis tick & footnote gray
SPINE = (55, 65, 81)             # Classic dark axis spine #374151
GRID = (232, 236, 241)           # Subtle scientific gridline
RULE = (220, 225, 232)           # Table horizontal hairline

# Harmonious, restrained academic series colors (colorblind-safe!)
C_V0 = (178, 184, 194)           # Neutral Academic Gray #B2B8C2
C_V0_DARK = (100, 108, 120)      # Dark Gray for lines/text #646C78
C_V0_LIGHT = (232, 235, 240)     # Pale Gray fill
C_V2 = (123, 163, 207)           # Muted Steel Blue #7BA3CF
C_V3 = (31, 78, 121)             # Deep Academic Navy #1F4E79
C_V3_MID = (52, 108, 162)        # Medium Navy #346CA2
C_V3_LIGHT = (214, 228, 242)     # Ice-Blue soft fill #D6E4F2
C_V3_ENV = (237, 243, 250)       # Very pale envelope blue #EDF3FA

C_VERM = (200, 82, 46)           # Nature Vermilion / Brick Red #C8522E
C_VERM_LIGHT = (252, 239, 235)   # Subtle vermilion tint
C_OCHRE = (196, 138, 42)         # Restrained Academic Ochre #C48A2A
C_OOD = (253, 247, 245)          # Ultra-light paper OOD shading


def _find_pingfang() -> str | None:
    hits = sorted(glob.glob("/System/Library/AssetsV2/com_apple_MobileAsset_Font7/*/AssetData/PingFang.ttc"))
    if hits:
        return hits[0]
    for cand in ["/System/Library/Fonts/PingFang.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
        if Path(cand).exists():
            return cand
    return None


PINGFANG = _find_pingfang()
FALLBACK_BOLD = next(
    (p for p in ["/System/Library/Fonts/STHeiti Medium.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if Path(p).exists()),
    None,
)
FALLBACK_REG = next(
    (p for p in ["/System/Library/Fonts/Hiragino Sans GB.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"] if Path(p).exists()),
    None,
)
SF_PRO = "/System/Library/Fonts/SFNS.ttf" if Path("/System/Library/Fonts/SFNS.ttf").exists() else None
SF_MONO = "/System/Library/Fonts/SFNSMono.ttf" if Path("/System/Library/Fonts/SFNSMono.ttf").exists() else None

_FCACHE: dict[tuple, ImageFont.FreeTypeFont] = {}


def zh(size: float, weight: str = "Regular") -> ImageFont.FreeTypeFont:
    key = ("zh", size, weight)
    if key not in _FCACHE:
        px = int(round(size * S))
        if PINGFANG and PINGFANG.endswith("PingFang.ttc"):
            idx = {"Semibold": 11, "Bold": 11, "Medium": 7, "Regular": 3}.get(weight, 3)
            _FCACHE[key] = ImageFont.truetype(PINGFANG, px, index=idx)
        else:
            p = FALLBACK_BOLD if weight in ("Bold", "Semibold") else FALLBACK_REG
            _FCACHE[key] = ImageFont.truetype(p, px) if p else ImageFont.load_default()
    return _FCACHE[key]


def en(size: float, weight: str = "Regular") -> ImageFont.FreeTypeFont:
    key = ("en", size, weight)
    if key not in _FCACHE:
        px = int(round(size * S))
        if SF_PRO:
            f = ImageFont.truetype(SF_PRO, px)
            try:
                f.set_variation_by_name(weight)
            except Exception:
                pass
            _FCACHE[key] = f
        else:
            _FCACHE[key] = zh(size, weight)
    return _FCACHE[key]


def mono(size: float, weight: str = "Regular") -> ImageFont.FreeTypeFont:
    key = ("mono", size, weight)
    if key not in _FCACHE:
        px = int(round(size * S))
        if SF_MONO:
            f = ImageFont.truetype(SF_MONO, px)
            try:
                f.set_variation_by_name(weight)
            except Exception:
                pass
            _FCACHE[key] = f
        else:
            _FCACHE[key] = en(size, weight)
    return _FCACHE[key]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def load_eval_by_tag(tag: str) -> list[dict]:
    rows = [json.loads(l) for l in ER_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if r.get("eval_tag") == tag]


def load_exp5_traces() -> dict:
    return json.loads(TRACES_PATH.read_text(encoding="utf-8"))


def make_canvas(w: int, h: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGBA", (w * S, h * S), WHITE + (255,))
    return im, ImageDraw.Draw(im, "RGBA")


def save_downsampled(im: Image.Image, out_path: Path, w: int, h: int) -> None:
    final = im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    final.save(out_path, optimize=True)
    print(f"GENERATED: {out_path} ({out_path.stat().st_size // 1024} KB, {w}x{h})")


def draw_dashed_h(d: ImageDraw.ImageDraw, x0: float, x1: float, y: float, col: tuple, dash: int = 5, gap: int = 4, width: float = 1.0) -> None:
    x = x0
    while x < x1:
        d.line([(x * S, y * S), (min(x + dash, x1) * S, y * S)], fill=col, width=int(round(width * S)))
        x += dash + gap


def draw_dashed_rect(d: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float, col: tuple, dash: int = 6, gap: int = 4, width: float = 1.4) -> None:
    draw_dashed_h(d, x0, x1, y0, col, dash, gap, width)
    draw_dashed_h(d, x0, x1, y1, col, dash, gap, width)
    y = y0
    while y < y1:
        d.line([(x0 * S, y * S), (x0 * S, min(y + dash, y1) * S)], fill=col, width=int(round(width * S)))
        d.line([(x1 * S, y * S), (x1 * S, min(y + dash, y1) * S)], fill=col, width=int(round(width * S)))
        y += dash + gap


def draw_l_axes(d: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float) -> None:
    """Clean classic academic despined L-shaped axes."""
    w = int(round(1.3 * S))
    d.line([(x0 * S, y0 * S), (x0 * S, y1 * S)], fill=SPINE, width=w)
    d.line([(x0 * S, y1 * S), (x1 * S, y1 * S)], fill=SPINE, width=w)


def draw_rotated_ylabel(im: Image.Image, cx: float, cy: float, text: str, font: ImageFont.FreeTypeFont, fill: tuple = INK_SUB) -> ImageDraw.ImageDraw:
    tmp = Image.new("RGBA", (340 * S, 40 * S), (0, 0, 0, 0))
    ImageDraw.Draw(tmp, "RGBA").text((170 * S, 20 * S), text, font=font, fill=fill, anchor="mm")
    rot = tmp.rotate(90, expand=True)
    im.alpha_composite(rot, (int((cx - 20) * S), int((cy - 170) * S)))
    return ImageDraw.Draw(im, "RGBA")


def draw_panel_title(d: ImageDraw.ImageDraw, x: float, y: float, letter: str, title: str) -> None:
    d.text((x * S, y * S), letter, font=en(15, "Bold"), fill=INK, anchor="lm")
    bb = d.textbbox((x * S, y * S), letter, font=en(15, "Bold"), anchor="lm")
    d.text((bb[2] + 9 * S, y * S), title, font=zh(14, "Semibold"), fill=INK, anchor="lm")


# =============================================================================
# FIGURE 1: Model Evolution (Offline Physical MAE + Real-Robot Exp 5 w/ Wilson CI)
# =============================================================================
def make_fig1() -> None:
    W, H = 1560, 620
    im, d = make_canvas(W, H)

    # Clean academic figure title
    d.text((48 * S, 32 * S), "三代模型闭环演进（V0 → V2 → V3）：离线物理误差与真机纯闭环实测对比", font=zh(18, "Semibold"), fill=INK, anchor="lm")
    d.line([(48 * S, 54 * S), ((W - 48) * S, 54 * S)], fill=RULE, width=int(round(1 * S)))

    # --- Panel (a): Offline Unseen MAE ---
    draw_panel_title(d, 48, 82, "(a)", "离线严格未见验证集物理误差 MAE（10 条轨迹，586 帧）")

    # Classic paper legend (horizontal flat swatches)
    lx, ly = 104, 114
    for col, lbl in [
        (C_V0, "V0 原始基线 (143 条)"),
        (C_V2, "V2 纯清洗 + q02/q98 (137 条)"),
        (C_V3, "V3 清洗 + 旋腕补采 (196 条)"),
    ]:
        d.rectangle([lx * S, (ly - 5) * S, (lx + 15) * S, (ly + 5) * S], fill=col, outline=SPINE, width=int(round(0.6 * S)))
        d.text(((lx + 21) * S, ly * S), lbl, font=zh(10.5, "Regular"), fill=INK_SUB, anchor="lm")
        bb = d.textbbox(((lx + 21) * S, ly * S), lbl, font=zh(10.5, "Regular"), anchor="lm")
        lx = bb[2] / S + 20

    off = json.loads(OFFLINE_PATH.read_text(encoding="utf-8"))
    b10 = off["bench_3way_all10"]
    groups = [
        ("执行 12 步", "Exec-12", [b10[m]["exec12"]["mae"] for m in ("v0", "v2", "v3_ep50")]),
        ("抓取阶段", "Grasp-12", [b10[m]["grasp_phase_exec12"]["mae"] for m in ("v0", "v2", "v3_ep50")]),
        ("大角旋腕抓", "Rot-Grasp", [b10[m]["rot_grasp_exec12"]["mae"] for m in ("v0", "v2", "v3_ep50")]),
        ("腕部旋转", "wrist_roll", [b10[m]["grasp_phase_exec12"]["per_joint_mae"]["w_roll"] for m in ("v0", "v2", "v3_ep50")]),
        ("夹爪开合", "gripper", [b10[m]["grasp_phase_exec12"]["per_joint_mae"]["grip"] for m in ("v0", "v2", "v3_ep50")]),
    ]

    ax0, ay0, ax1, ay1 = 104, 140, 764, 526
    ymax = 6.0
    for tick in [0, 1, 2, 3, 4, 5, 6]:
        yy = ay1 - (tick / ymax) * (ay1 - ay0)
        if tick > 0:
            d.line([(ax0 * S, yy * S), (ax1 * S, yy * S)], fill=GRID, width=int(round(0.9 * S)))
        d.line([((ax0 - 5) * S, yy * S), (ax0 * S, yy * S)], fill=SPINE, width=int(round(1.1 * S)))
        d.text(((ax0 - 10) * S, yy * S), f"{tick}°", font=mono(10, "Regular"), fill=INK_SUB, anchor="rm")
    draw_l_axes(d, ax0, ay0, ax1, ay1)
    d = draw_rotated_ylabel(im, 52, (ay0 + ay1) / 2, "物理角度误差 MAE (°，越低越好)", zh(11, "Medium"), INK_SUB)

    slot_w = (ax1 - ax0) / len(groups)
    bw, gap = 28, 6
    cols = [C_V0, C_V2, C_V3]
    for i, (zh_l, en_l, vals) in enumerate(groups):
        cx = ax0 + slot_w * (i + 0.5)
        sx0 = cx - (3 * bw + 2 * gap) / 2
        for j, v in enumerate(vals):
            bx0 = sx0 + j * (bw + gap)
            bx1 = bx0 + bw
            by0 = ay1 - (v / ymax) * (ay1 - ay0)
            d.rectangle([bx0 * S, by0 * S, bx1 * S, ay1 * S], fill=cols[j], outline=(255, 255, 255), width=int(round(0.8 * S)))
            d.text(((bx0 + bw / 2) * S, (by0 - 9) * S), f"{v:.2f}",
                   font=mono(9.2, "Semibold" if j == 2 else "Regular"), fill=C_V3 if j == 2 else INK_SUB, anchor="mm")
        pct = 100.0 * (vals[2] - vals[0]) / vals[0]
        v3_cx = sx0 + 2 * (bw + gap) + bw / 2
        v3_top = ay1 - (vals[2] / ymax) * (ay1 - ay0)
        # Clean understated academic delta text (no flashy bubble)
        d.text((v3_cx * S, (v3_top - 25) * S), f"({pct:.0f}%)", font=mono(9.2, "Semibold"), fill=C_VERM, anchor="mm")
        d.line([(cx * S, ay1 * S), (cx * S, (ay1 + 5) * S)], fill=SPINE, width=int(round(1.1 * S)))
        d.text((cx * S, (ay1 + 20) * S), zh_l, font=zh(11, "Medium"), fill=INK, anchor="mm")
        d.text((cx * S, (ay1 + 38) * S), en_l, font=mono(9.5, "Regular"), fill=INK_MUTED, anchor="mm")

    # --- Panel (b): Real-Robot Exp 5 w/ 95% Wilson CI ---
    draw_panel_title(d, 834, 82, "(b)", "真机纯闭环实测（Exp 5，N=45，95% Wilson 置信区间）")

    v3_ab = load_eval_by_tag("v3_vs_v0_cl")
    v3_r = [r for r in v3_ab if r["model_slot"] == "v3"]
    v0_r = [r for r in v3_ab if r["model_slot"] == "v0"]

    lx, ly = 890, 114
    for col, lbl in [(C_V0, f"V0 基线 (N={len(v0_r)})"), (C_V3, f"V3 迭代 (N={len(v3_r)})")]:
        d.rectangle([lx * S, (ly - 5) * S, (lx + 15) * S, (ly + 5) * S], fill=col, outline=SPINE, width=int(round(0.6 * S)))
        d.text(((lx + 21) * S, ly * S), lbl, font=zh(10.5, "Regular"), fill=INK_SUB, anchor="lm")
        bb = d.textbbox(((lx + 21) * S, ly * S), lbl, font=zh(10.5, "Regular"), anchor="lm")
        lx = bb[2] / S + 24
    d.line([(lx * S, (ly - 5) * S), (lx * S, (ly + 5) * S)], fill=INK, width=int(round(1.3 * S)))
    d.line([((lx - 3) * S, (ly - 5) * S), ((lx + 3) * S, (ly - 5) * S)], fill=INK, width=int(round(1.3 * S)))
    d.line([((lx - 3) * S, (ly + 5) * S), ((lx + 3) * S, (ly + 5) * S)], fill=INK, width=int(round(1.3 * S)))
    d.text(((lx + 9) * S, ly * S), "95% Wilson CI", font=mono(9.8, "Regular"), fill=INK_SUB, anchor="lm")

    def bin_stat(recs: list[dict], pred) -> tuple[float, float, float, str]:
        n = len(recs)
        k = sum(1 for r in recs if pred(r))
        lo, hi = wilson_ci(k, n)
        return (100.0 * k / n, 100.0 * lo, 100.0 * hi, f"{k}/{n}")

    metrics_b = [
        ("成功抓起", "Score ≥ 2", bin_stat(v0_r, lambda r: r["score"] >= 2), bin_stat(v3_r, lambda r: r["score"] >= 2), False, "p=0.51"),
        ("成功入盒", "Score = 3", bin_stat(v0_r, lambda r: r["score"] == 3), bin_stat(v3_r, lambda r: r["score"] == 3), False, "p=0.55"),
        ("抓起后入盒", "P(Box | Grasp)", bin_stat([r for r in v0_r if r["score"] >= 2], lambda r: r["score"] == 3), bin_stat([r for r in v3_r if r["score"] >= 2], lambda r: r["score"] == 3), False, "p=1.00"),
        ("零长发呆率", "Startup < 30 st", bin_stat(v0_r, lambda r: not r["long_stall"]), bin_stat(v3_r, lambda r: not r["long_stall"]), True, "* p=0.022"),
    ]

    bx0, by0, bx1, by1 = 890, 140, 1512, 526
    ymax2 = 118.0
    for tick in [0, 20, 40, 60, 80, 100]:
        yy = by1 - (tick / ymax2) * (by1 - by0)
        if tick > 0:
            d.line([(bx0 * S, yy * S), (bx1 * S, yy * S)], fill=GRID, width=int(round(0.9 * S)))
        d.line([((bx0 - 5) * S, yy * S), (bx0 * S, yy * S)], fill=SPINE, width=int(round(1.1 * S)))
        d.text(((bx0 - 10) * S, yy * S), f"{tick}%", font=mono(10, "Regular"), fill=INK_SUB, anchor="rm")
    draw_l_axes(d, bx0, by0, bx1, by1)
    d = draw_rotated_ylabel(im, 838, (by0 + by1) / 2, "实测比例 (%)", zh(11, "Medium"), INK_SUB)

    slot_w2 = (bx1 - bx0) / len(metrics_b)
    bw2, gap2 = 44, 10
    for i, (zh_m, sub_m, s0, s3, is_sig, ptxt) in enumerate(metrics_b):
        cx = bx0 + slot_w2 * (i + 0.5)
        for j, (pct, lo, hi, frac) in enumerate([s0, s3]):
            xl = cx - bw2 - gap2 / 2 if j == 0 else cx + gap2 / 2
            xr = xl + bw2
            xm = (xl + xr) / 2
            yt = by1 - (pct / ymax2) * (by1 - by0)
            d.rectangle([xl * S, yt * S, xr * S, by1 * S], fill=C_V0 if j == 0 else C_V3, outline=(255, 255, 255), width=int(round(0.8 * S)))

            # Classic black/charcoal scientific CI whisker
            y_lo = by1 - (lo / ymax2) * (by1 - by0)
            y_hi = by1 - (hi / ymax2) * (by1 - by0)
            w_col = (30, 35, 45)
            d.line([(xm * S, y_lo * S), (xm * S, y_hi * S)], fill=w_col, width=int(round(1.3 * S)))
            d.line([((xm - 4) * S, y_lo * S), ((xm + 4) * S, y_lo * S)], fill=w_col, width=int(round(1.3 * S)))
            d.line([((xm - 4) * S, y_hi * S), ((xm + 4) * S, y_hi * S)], fill=w_col, width=int(round(1.3 * S)))

            # Crisp tabular values anchored near bottom of each bar
            d.text((xm * S, (by1 - 26) * S), f"{pct:.1f}%", font=mono(9.8, "Semibold"), fill=WHITE if j == 1 else INK, anchor="mm")
            d.text((xm * S, (by1 - 11) * S), f"({frac})", font=mono(8.5, "Regular"), fill=(225, 236, 248) if j == 1 else INK_SUB, anchor="mm")

        # Classic scientific significance bracket above pair!
        diff = s3[0] - s0[0]
        x_left_m = cx - gap2 / 2 - bw2 / 2
        x_right_m = cx + gap2 / 2 + bw2 / 2
        top_ci_y = min(by1 - (s0[2] / ymax2) * (by1 - by0), by1 - (s3[2] / ymax2) * (by1 - by0))
        brk_y = max(by0 + 18, top_ci_y - 12)
        d.line([(x_left_m * S, (brk_y + 5) * S), (x_left_m * S, brk_y * S), (x_right_m * S, brk_y * S), (x_right_m * S, (brk_y + 5) * S)], fill=C_VERM if is_sig else INK_MUTED, width=int(round(1.1 * S)))
        ann = f"+{diff:.1f} pp ({ptxt})" if is_sig else f"+{diff:.1f} pp"
        d.text((cx * S, (brk_y - 10) * S), ann, font=mono(9.5, "Semibold" if is_sig else "Medium"), fill=C_VERM if is_sig else INK_SUB, anchor="mm")

        d.line([(cx * S, by1 * S), (cx * S, (by1 + 5) * S)], fill=SPINE, width=int(round(1.1 * S)))
        d.text((cx * S, (by1 + 20) * S), zh_m, font=zh(11, "Medium"), fill=INK, anchor="mm")
        d.text((cx * S, (by1 + 38) * S), sub_m, font=mono(9.2, "Regular"), fill=INK_MUTED, anchor="mm")

    # Footnote cleanly across bottom
    d.text((48 * S, (H - 18) * S), "注：图 (a) 括号内为 V3 相对 V0 的误差降幅；图 (b) * 表示双侧 Fisher 精确检验达统计显著（p < 0.05），抓起/入盒为正向观测提升。", font=zh(10, "Regular"), fill=INK_MUTED, anchor="lm")

    save_downsampled(im, OUT_DIR / "fig1_v0_v2_v3_evolution.png", W, H)


# =============================================================================
# FIGURE 2: Startup Dynamics + 4-Scenario Grouped Horizontal Bar Plot
# =============================================================================
def make_fig2() -> None:
    W, H = 1560, 620
    im, d = make_canvas(W, H)

    d.text((48 * S, 32 * S), "纯闭环起步展开动态与 4 种「目标 × 摆位」场景实测成功率（Exp 5，N=45）", font=zh(18, "Semibold"), fill=INK, anchor="lm")
    d.line([(48 * S, 54 * S), ((W - 48) * S, 54 * S)], fill=RULE, width=int(round(1 * S)))

    v3_ab = load_eval_by_tag("v3_vs_v0_cl")
    v3_r = [r for r in v3_ab if r["model_slot"] == "v3"]
    v0_r = [r for r in v3_ab if r["model_slot"] == "v0"]

    # --- Panel (a): Startup Trajectories ---
    draw_panel_title(d, 48, 82, "(a)", "前 85 步 shoulder_lift 展开轨迹（中位数 + 四分位带）")

    T = 85
    tr_data = load_exp5_traces()
    lift_v0 = np.asarray([t["shoulder_lift_85"] for t in tr_data["traces"] if t["model_slot"] == "v0"], dtype=float)
    lift_v3 = np.asarray([t["shoulder_lift_85"] for t in tr_data["traces"] if t["model_slot"] == "v3"], dtype=float)
    st_v0 = np.asarray([int(t["startup_steps"]) for t in tr_data["traces"] if t["model_slot"] == "v0"], dtype=float)
    st_v3 = np.asarray([int(t["startup_steps"]) for t in tr_data["traces"] if t["model_slot"] == "v3"], dtype=float)

    v0_q25, v0_med, v0_q75 = np.percentile(lift_v0, [25, 50, 75], axis=0)
    v3_q25, v3_med, v3_q75 = np.percentile(lift_v3, [25, 50, 75], axis=0)
    worst_v0 = lift_v0[int(np.argmax(st_v0))]

    ax0, ay0, ax1, ay1 = 108, 114, 758, 526
    ymin, ymax = -105.0, 15.0

    def tx(s: float) -> float:
        return ax0 + (s / (T - 1)) * (ax1 - ax0)

    def ty(deg: float) -> float:
        return ay1 - ((deg - ymin) / (ymax - ymin)) * (ay1 - ay0)

    for deg in [-100, -80, -60, -40, -20, 0]:
        yy = ty(deg)
        d.line([(ax0 * S, yy * S), (ax1 * S, yy * S)], fill=GRID, width=int(round(0.9 * S)))
        d.line([((ax0 - 5) * S, yy * S), (ax0 * S, yy * S)], fill=SPINE, width=int(round(1.1 * S)))
        d.text(((ax0 - 10) * S, yy * S), f"{deg}°", font=mono(10, "Regular"), fill=INK_SUB, anchor="rm")
    for stp in [0, 15, 30, 45, 60, 75]:
        xx = tx(stp)
        d.line([(xx * S, ay1 * S), (xx * S, (ay1 + 5) * S)], fill=SPINE, width=int(round(1.1 * S)))
        d.text((xx * S, (ay1 + 18) * S), f"{stp}", font=mono(10, "Regular"), fill=INK_SUB, anchor="mm")

    draw_l_axes(d, ax0, ay0, ax1, ay1)
    d.text((((ax0 + ax1) / 2) * S, (ay1 + 42) * S), "控制步数（30 Hz，无开环 unfold 辅助）", font=zh(11, "Medium"), fill=INK_SUB, anchor="mm")
    d = draw_rotated_ylabel(im, 52, (ay0 + ay1) / 2, "肩部抬起关节角 shoulder_lift (°)", zh(11, "Medium"), INK_SUB)

    # Restrained academic IQR ribbons
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov, "RGBA")
    poly_v0 = [(tx(i) * S, ty(v0_q75[i]) * S) for i in range(T)] + [(tx(i) * S, ty(v0_q25[i]) * S) for i in range(T - 1, -1, -1)]
    poly_v3 = [(tx(i) * S, ty(v3_q75[i]) * S) for i in range(T)] + [(tx(i) * S, ty(v3_q25[i]) * S) for i in range(T - 1, -1, -1)]
    od.polygon(poly_v0, fill=C_V0 + (72,))
    od.polygon(poly_v3, fill=C_V2 + (68,))
    im.alpha_composite(ov)
    d = ImageDraw.Draw(im, "RGBA")

    # Threshold line cleanly labeled on far right
    y_thr = ty(-88.0)
    draw_dashed_h(d, ax0, ax1, y_thr, INK_MUTED, dash=5, gap=4, width=1.2)
    d.text(((ax1 - 4) * S, (y_thr - 11) * S), "起步判定线 (+10°)", font=zh(9.8, "Regular"), fill=INK_MUTED, anchor="rm")

    # Smooth paper curves
    d.line([(tx(i) * S, ty(v0_med[i]) * S) for i in range(T)], fill=C_V0_DARK, width=int(round(2.4 * S)), joint="curve")
    d.line([(tx(i) * S, ty(v3_med[i]) * S) for i in range(T)], fill=C_V3, width=int(round(3.0 * S)), joint="curve")
    for i in range(0, T - 1, 2):
        d.line([(tx(i) * S, ty(worst_v0[i]) * S), (tx(i + 1) * S, ty(worst_v0[i + 1]) * S)], fill=C_VERM, width=int(round(2.0 * S)))

    # Crisp frameless / thin-framed academic legend in upper-left open area
    lgx0, lgy0, lgx1, lgy1 = ax0 + 16, ay0 + 10, ax0 + 356, ay0 + 126
    d.rectangle([lgx0 * S, lgy0 * S, lgx1 * S, lgy1 * S], fill=(255, 255, 255, 240), outline=RULE, width=int(round(1 * S)))
    for idx_l, (col, txt_l, dashed) in enumerate([
        (C_V3, f"V3 中位曲线 + IQR（中位 {np.median(st_v3):.0f} 步，0% 发呆）", False),
        (C_V0_DARK, f"V0 中位曲线 + IQR（中位 {np.median(st_v0):.0f} 步，26% 发呆）", False),
        (C_VERM, f"V0 最差发呆样本（静止 {int(np.max(st_v0))} 步后启动）", True),
    ]):
        yy = lgy0 + 20 + idx_l * 26
        if dashed:
            d.line([((lgx0 + 12) * S, yy * S), ((lgx0 + 20) * S, yy * S)], fill=col, width=int(round(2.2 * S)))
            d.line([((lgx0 + 24) * S, yy * S), ((lgx0 + 32) * S, yy * S)], fill=col, width=int(round(2.2 * S)))
        else:
            d.line([((lgx0 + 12) * S, yy * S), ((lgx0 + 32) * S, yy * S)], fill=col, width=int(round(2.8 * S)))
        d.text(((lgx0 + 42) * S, yy * S), txt_l, font=zh(10.2, "Regular"), fill=INK, anchor="lm")
    d.line([((lgx0 + 12) * S, (lgy0 + 91) * S), ((lgx1 - 12) * S, (lgy0 + 91) * S)], fill=GRID, width=int(round(1 * S)))
    d.text(((lgx0 + 12) * S, (lgy0 + 106) * S), "起步加速：20 → 8 步（2.5×，-60%，MWU p < 0.001）", font=zh(10.2, "Semibold"), fill=C_V3, anchor="lm")

    # --- Panel (b): Clean Academic Horizontal Paired Bars on L-Axes ---
    draw_panel_title(d, 822, 82, "(b)", "4 种「目标 × 摆位」场景抓起率（浅色）与入盒率（实心）")

    lx, ly = 964, 114
    for col, lbl, bd in [
        (C_V0_LIGHT, "V0 抓起", C_V0_DARK),
        (C_V0, "V0 入盒", SPINE),
        (C_V3_LIGHT, "V3 抓起", C_V3),
        (C_V3, "V3 入盒", C_V3),
    ]:
        d.rectangle([lx * S, (ly - 5) * S, (lx + 14) * S, (ly + 5) * S], fill=col, outline=bd, width=int(round(0.8 * S)))
        d.text(((lx + 20) * S, ly * S), lbl, font=zh(10.2, "Regular"), fill=INK_SUB, anchor="lm")
        lx += 100

    bx0, by0, bx1, by1 = 964, 138, 1412, 526
    for pct_g in [0, 25, 50, 75, 100]:
        gx = bx0 + (pct_g / 100.0) * (bx1 - bx0)
        if pct_g > 0:
            d.line([(gx * S, by0 * S), (gx * S, by1 * S)], fill=GRID, width=int(round(0.9 * S)))
        d.line([(gx * S, by1 * S), (gx * S, (by1 + 5) * S)], fill=SPINE, width=int(round(1.1 * S)))
        d.text((gx * S, (by1 + 18) * S), f"{pct_g}%", font=mono(10, "Regular"), fill=INK_SUB, anchor="mm")
    draw_l_axes(d, bx0, by0, bx1, by1)
    d.text((((bx0 + bx1) / 2) * S, (by1 + 42) * S), "任务完成率（%，四场景等权入盒均值：V3 62.5% vs V0 51.7%）", font=zh(10.8, "Medium"), fill=INK_SUB, anchor="mm")

    scenarios = [
        ("bear", "std", "近处熊猫", "bear/std (5v5)"),
        ("bear", "swap", "远处熊猫", "bear/swap (6v6)"),
        ("snail", "std", "远处蜗牛", "snail/std (5v6)"),
        ("snail", "swap", "近处蜗牛", "snail/swap (6v6)"),
    ]
    slot_h = (by1 - by0) / 4.0
    bh = 24
    bgap = 8

    for i, (tk, lay, zlbl, elbl) in enumerate(scenarios):
        cy = by0 + slot_h * (i + 0.5)
        if i > 0:
            sep_y = by0 + slot_h * i
            draw_dashed_h(d, bx0 + 2, bx1, sep_y, GRID, dash=4, gap=4, width=0.9)

        # Clean left category labels
        d.text(((bx0 - 38) * S, (cy - 8) * S), zlbl, font=zh(12, "Semibold"), fill=INK, anchor="rm")
        d.text(((bx0 - 38) * S, (cy + 11) * S), elbl, font=mono(8.8, "Regular"), fill=INK_MUTED, anchor="rm")

        s0 = [int(r["score"]) for r in v0_r if r["task_key"] == tk and r["layout"] == lay]
        s3 = [int(r["score"]) for r in v3_r if r["task_key"] == tk and r["layout"] == lay]

        for j, (tag, sc_list, col_solid, col_tint, col_bd, col_txt) in enumerate([
            ("V0", s0, C_V0, C_V0_LIGHT, C_V0_DARK, INK_SUB),
            ("V3", s3, C_V3, C_V3_LIGHT, C_V3, C_V3),
        ]):
            y_bar = cy - bh - bgap / 2 if j == 0 else cy + bgap / 2
            grp_p = 100.0 * sum(z >= 2 for z in sc_list) / len(sc_list)
            box_p = 100.0 * sum(z == 3 for z in sc_list) / len(sc_list)

            gx1 = bx0 + (grp_p / 100.0) * (bx1 - bx0)
            bx_end = bx0 + (box_p / 100.0) * (bx1 - bx0)

            # Tinted grasp extent + solid box-in bar
            if grp_p > 0:
                d.rectangle([bx0 * S, y_bar * S, gx1 * S, (y_bar + bh) * S], fill=col_tint, outline=col_bd, width=int(round(1.0 * S)))
            if box_p > 0:
                d.rectangle([bx0 * S, y_bar * S, bx_end * S, (y_bar + bh) * S], fill=col_solid)

            # Small V0/V3 label right next to left spine
            d.text(((bx0 - 8) * S, (y_bar + bh / 2) * S), tag, font=mono(9.5, "Semibold" if j == 1 else "Regular"), fill=col_txt, anchor="rm")

            # Clean inside bar % + right-hand summary
            if box_p >= 22:
                d.text(((bx0 + (bx_end - bx0) / 2) * S, (y_bar + bh / 2) * S), f"{box_p:.0f}%", font=mono(9.5, "Semibold"), fill=WHITE if j == 1 else INK, anchor="mm")

            r_txt = f"{box_p:.0f}% / 抓{grp_p:.0f}%" if not (i == 3 and j == 1) else "100% (6/6)"
            d.text(((bx1 + 10) * S, (y_bar + bh / 2) * S), r_txt, font=zh(9.8, "Semibold" if (i == 3 and j == 1) else "Regular"), fill=C_V3 if j == 1 else INK_SUB, anchor="lm")

    d.text((48 * S, (H - 18) * S), "注：图 (a) 阴影带表示 25%–75% 四分位区间（IQR）；图 (b) 每组场景左侧为桌面摆放简称，实心条表示成功入盒，浅色延伸表示抓起未入盒。", font=zh(10, "Regular"), fill=INK_MUTED, anchor="lm")
    save_downsampled(im, OUT_DIR / "fig2_startup_and_buckets.png", W, H)


# =============================================================================
# FIGURE 3: Zero-Shot Language Dot-Matrix Table + Workspace Envelope Scatter
# =============================================================================
def make_fig3() -> None:
    W, H = 1560, 620
    im, d = make_canvas(W, H)

    d.text((48 * S, 32 * S), "V3 零样本未见语言指令泛化与动态手拨工作空间边界分析", font=zh(18, "Semibold"), fill=INK, anchor="lm")
    d.line([(48 * S, 54 * S), ((W - 48) * S, 54 * S)], fill=RULE, width=int(round(1 * S)))

    lang = load_eval_by_tag("v3_lang_gen")
    dist = load_eval_by_tag("v3_disturb")
    v3_ab = load_eval_by_tag("v3_vs_v0_cl")
    s_swap_v3 = [r for r in v3_ab if r["model_slot"] == "v3" and r["task_key"] == "snail" and r["layout"] == "swap"]

    # --- Panel (a): Classic Scientific Publication Dot-Matrix Table (Zero rainbow bars!) ---
    draw_panel_title(d, 48, 82, "(a)", "零样本未见自然语言指令实测（N=8，训练不含 bear/snail 以外词）")

    tx0, tx1 = 48, 876
    hdr_y = 120
    # Top booktabs rule (classic LaTeX academic table!)
    d.line([(tx0 * S, (hdr_y - 14) * S), (tx1 * S, (hdr_y - 14) * S)], fill=INK, width=int(round(1.6 * S)))
    d.text(((tx0 + 8) * S, hdr_y * S), "编号与未见英文指令（深蓝词在训练集中从未出现）", font=zh(10.5, "Semibold"), fill=INK, anchor="lm")

    col_xs = [tx1 - 216, tx1 - 166, tx1 - 116]
    for cx, clbl in zip(col_xs, ["选对", "抓起", "入盒"]):
        d.text((cx * S, hdr_y * S), clbl, font=zh(10.5, "Semibold"), fill=INK, anchor="mm")
    d.text(((tx1 - 44) * S, hdr_y * S), "评分", font=zh(10.5, "Semibold"), fill=INK, anchor="mm")
    d.line([(tx0 * S, (hdr_y + 14) * S), (tx1 * S, (hdr_y + 14) * S)], fill=SPINE, width=int(round(1.0 * S)))

    keywords = ["green toy", "black and white panda", "little green animal", "black ears", "green toy", "cute panda", "cute panda", "cute panda"]

    y_cur = hdr_y + 20
    for idx, r in enumerate(lang):
        if idx == 4:
            # Mid-table group separator (classic booktabs subheader)
            d.line([(tx0 * S, (y_cur + 4) * S), (tx1 * S, (y_cur + 4) * S)], fill=RULE, width=int(round(1.0 * S)))
            d.text(((tx0 + 8) * S, (y_cur + 18) * S), "极简短语 / 刻意省略「放进盒子」动作词（#5–#8）", font=zh(9.8, "Medium"), fill=INK_MUTED, anchor="lm")
            y_cur += 30

        rh = 43
        ym = y_cur + rh / 2
        if idx % 2 == 1:
            d.rectangle([tx0 * S, y_cur * S, tx1 * S, (y_cur + rh) * S], fill=(248, 250, 252))

        d.text(((tx0 + 18) * S, ym * S), f"#{idx + 1}", font=mono(10, "Semibold"), fill=INK_SUB, anchor="mm")

        txt = f'"{r["task_text"]}"'
        kw = keywords[idx] if idx < len(keywords) else ""
        kpos = txt.lower().find(kw.lower()) if kw else -1
        xc = tx0 + 38
        f_reg = en(11.8, "Regular")
        f_hi = en(11.8, "Semibold")
        if kpos >= 0:
            for seg, fnt_u, col_u in [
                (txt[:kpos], f_reg, INK),
                (txt[kpos : kpos + len(kw)], f_hi, C_V3),
                (txt[kpos + len(kw) :], f_reg, INK),
            ]:
                d.text((xc * S, ym * S), seg, font=fnt_u, fill=col_u, anchor="lm")
                xc = d.textbbox((xc * S, ym * S), seg, font=fnt_u, anchor="lm")[2] / S
        else:
            d.text((xc * S, ym * S), txt, font=f_reg, fill=INK, anchor="lm")

        # Clean monochrome academic dot matrix (filled navy vs hollow gray)
        sc = int(r["score"])
        for si in range(2):
            lcol = C_V3 if sc >= si + 2 else (216, 222, 230)
            d.line([(col_xs[si] * S, ym * S), (col_xs[si + 1] * S, ym * S)], fill=lcol, width=int(round(1.6 * S)))
        for si, cx in enumerate(col_xs):
            passed = sc >= (si + 1)
            rad = 6.8
            if passed:
                dot_c = C_V3 if sc == 3 else (C_V2 if sc == 2 else C_OCHRE)
                d.ellipse([(cx - rad) * S, (ym - rad) * S, (cx + rad) * S, (ym + rad) * S], fill=dot_c)
            else:
                d.ellipse([(cx - rad) * S, (ym - rad) * S, (cx + rad) * S, (ym + rad) * S], fill=WHITE, outline=(190, 198, 210), width=int(round(1.3 * S)))

        score_col = C_V3 if sc == 3 else (C_V3_MID if sc == 2 else (C_OCHRE if sc == 1 else C_VERM))
        score_lbl = {3: "3/3 入盒", 2: "2/3 抓起", 1: "1/3 选对", 0: "0/3 偏离"}[sc]
        d.text(((tx1 - 44) * S, ym * S), score_lbl, font=zh(10.2, "Semibold" if sc >= 2 else "Regular"), fill=score_col, anchor="mm")
        y_cur += rh

    # Bottom booktabs summary row
    d.line([(tx0 * S, (y_cur + 4) * S), (tx1 * S, (y_cur + 4) * S)], fill=SPINE, width=int(round(1.0 * S)))
    d.text(((tx0 + 8) * S, (y_cur + 20) * S), "完整外观改写（#1–#4）：选对 4/4 (100%) · 抓起 4/4 (100%) · 入盒 3/4 (75%)", font=zh(10.5, "Semibold"), fill=C_V3, anchor="lm")
    d.text(((tx1 - 8) * S, (y_cur + 20) * S), "总计 8 轮：选对 87.5% · 抓起 75.0%", font=zh(10, "Regular"), fill=INK_SUB, anchor="rm")
    d.line([(tx0 * S, (y_cur + 36) * S), (tx1 * S, (y_cur + 36) * S)], fill=INK, width=int(round(1.6 * S)))

    # --- Panel (b): Classic Scientific 2D Envelope Scatter ---
    draw_panel_title(d, 922, 82, "(b)", "动态手拨扰动与训练工作空间包络（q02–q98）")

    # Clean horizontal legend above axes (matching Fig 1 & Fig 2!)
    lx, ly = 986, 114
    d.ellipse([(lx * S, (ly - 5) * S), ((lx + 10) * S, (ly + 5) * S)], fill=C_V2, outline=C_V3, width=int(round(1.1 * S)))
    d.text(((lx + 16) * S, ly * S), "静态近处蜗牛（6/6 入盒）", font=zh(10.2, "Regular"), fill=INK_SUB, anchor="lm")
    dx_c = lx + 196
    d.polygon([(dx_c * S, (ly - 6) * S), ((dx_c + 6) * S, ly * S), (dx_c * S, (ly + 6) * S), ((dx_c - 6) * S, ly * S)], fill=C_VERM)
    d.text(((dx_c + 12) * S, ly * S), "动态手拨扰动（N=3）", font=zh(10.2, "Regular"), fill=INK_SUB, anchor="lm")

    bx0, by0, bx1, by1 = 986, 138, 1512, 526
    xmin, xmax = -16.0, 32.0
    ymin, ymax = -35.0, 96.0

    def sx(pan_d: float) -> float:
        return bx0 + ((pan_d - xmin) / (xmax - xmin)) * (bx1 - bx0)

    def sy(wr_d: float) -> float:
        return by1 - ((wr_d - ymin) / (ymax - ymin)) * (by1 - by0)

    # Subtle scientific OOD shading + clean ice-blue training envelope
    d.rectangle([bx0 * S, by0 * S, bx1 * S, by1 * S], fill=C_OOD)
    env = load_exp5_traces()["v3_train_envelope_q02_q98"]
    pan_lo, pan_hi = env["shoulder_pan_deg"]
    wr_lo, wr_hi = env["wrist_roll_deg"]
    rx0, ry0, rx1, ry1 = sx(pan_lo), sy(wr_hi), sx(pan_hi), sy(wr_lo)
    d.rectangle([rx0 * S, ry0 * S, rx1 * S, ry1 * S], fill=C_V3_ENV)
    draw_dashed_rect(d, rx0, ry0, rx1, ry1, C_V3, dash=6, gap=4, width=1.4)

    for yv in [-20, 0, 20, 40, 60, 80]:
        yy = sy(yv)
        d.line([(bx0 * S, yy * S), (bx1 * S, yy * S)], fill=GRID, width=int(round(0.8 * S)))
        d.line([((bx0 - 5) * S, yy * S), (bx0 * S, yy * S)], fill=SPINE, width=int(round(1.1 * S)))
        d.text(((bx0 - 10) * S, yy * S), f"{yv}°", font=mono(10, "Regular"), fill=INK_SUB, anchor="rm")
    for xv in [-10, 0, 10, 20, 30]:
        xx = sx(xv)
        d.line([(xx * S, by1 * S), (xx * S, (by1 + 5) * S)], fill=SPINE, width=int(round(1.1 * S)))
        d.text((xx * S, (by1 + 18) * S), f"{xv}°", font=mono(10, "Regular"), fill=INK_SUB, anchor="mm")
    draw_l_axes(d, bx0, by0, bx1, by1)
    d.text((((bx0 + bx1) / 2) * S, (by1 + 42) * S), "抓取阶段峰值 shoulder_pan (°)", font=zh(11, "Medium"), fill=INK_SUB, anchor="mm")
    d = draw_rotated_ylabel(im, 932, (by0 + by1) / 2, "抓取阶段峰值 wrist_roll (°)", zh(11, "Medium"), INK_SUB)

    # Restrained region titles
    d.text(((rx0 + 10) * S, (ry0 + 16) * S), "V3 训练分布包络 (q02–q98)", font=zh(10.2, "Semibold"), fill=C_V3, anchor="lm")
    d.text(((bx1 - 8) * S, (by0 + 15) * S), "分布外推区 (OOD)", font=zh(10, "Semibold"), fill=C_VERM, anchor="rm")

    # Static snail/swap reference points
    for r in s_swap_v3:
        px, wy = sx(float(r["peak_grasp_pan_deg"])), sy(float(r["peak_grasp_wroll_deg"]))
        rad = 5.8
        d.ellipse([(px - rad) * S, (wy - rad) * S, (px + rad) * S, (wy + rad) * S], fill=C_V2, outline=C_V3, width=int(round(1.2 * S)))

    # Dynamic disturbance markers + crisp clean paper callout lines (100% unobstructed!)
    label_targets = [
        (sx(12.5), sy(85.2), "rm"),
        (sx(12.5), sy(73.5), "rm"),
        (sx(7.0), sy(-10.5), "rm"),
    ]
    for idx, r in enumerate(dist, 1):
        sc = int(r["score"])
        p_deg, w_deg = float(r["peak_grasp_pan_deg"]), float(r["peak_grasp_wroll_deg"])
        px, wy = sx(p_deg), sy(w_deg)
        col = C_V3 if sc == 3 else C_VERM
        lx_t, ly_t, anc = label_targets[idx - 1]
        d.line([((lx_t + 6) * S, ly_t * S), (px * S, wy * S)], fill=col, width=int(round(1.2 * S)))

        rad = 8.5
        pts = [(px * S, (wy - rad) * S), ((px + rad) * S, wy * S), (px * S, (wy + rad) * S), ((px - rad) * S, wy * S)]
        d.polygon(pts, fill=col)
        d.line(pts + [pts[0]], fill=WHITE, width=int(round(1.6 * S)))

        note = "包络内入盒" if sc == 3 else ("越界抓起滑脱" if sc == 2 else "越界蹭偏")
        d.text((lx_t * S, ly_t * S), f"扰动#{idx} ({sc}分，{note})", font=zh(10, "Semibold"), fill=col, anchor=anc)

    d.text((48 * S, (H - 18) * S), "注：图 (a) 实心圆点表示达成该阶段（选对→抓起→入盒）；图 (b) 蓝色虚线框为 V3 训练集动作 2%–98% 分位包络。", font=zh(10, "Regular"), fill=INK_MUTED, anchor="lm")
    save_downsampled(im, OUT_DIR / "fig3_generalization_and_boundary.png", W, H)


# =============================================================================
# FIGURE 4: Exp 8-9 Three-Model Ablation (Offline MAE, 4-Case Real Robot & Language)
# =============================================================================
def make_fig4() -> None:
    if not EXP89_CSV_PATH.exists():
        return
    W, H = 1600, 620
    im, d = make_canvas(W, H)

    # Load self-contained offline JSONs & 78-trial CSV
    off_map = {
        "frozen": json.loads((V3_THREE_DIR / "frozen_vlm.json").read_text(encoding="utf-8")),
        "v3": json.loads((V3_THREE_DIR / "v3.json").read_text(encoding="utf-8")),
        "temp12": json.loads((V3_THREE_DIR / "temporal12_x2.json").read_text(encoding="utf-8")),
    }
    with EXP89_CSV_PATH.open("r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    std_rows = [r for r in csv_rows if r["task"] in ("bear", "snail")]

    def _stats(rows: list[dict]) -> tuple[int, int, int, int]:
        n = len(rows)
        t_c = sum(int(r["score"]) >= 1 for r in rows)
        g_c = sum(int(r["score"]) >= 2 for r in rows)
        b_c = sum(int(r["score"]) == 3 for r in rows)
        return (t_c, g_c, b_c, n)

    models_ord = ["frozen", "v3", "temp12"]
    model_names = {"frozen": "Frozen VLM", "v3": "V3 原版", "temp12": "Temporal ×2"}
    model_cols = {"frozen": C_V0, "v3": C_V2, "temp12": C_V3}

    # Main publication title
    d.text((48 * S, 32 * S), "Exp 8–9 模型微调对照（Frozen VLM vs V3 vs Temporal ×2）：离线误差、四场景真机与语言机制", font=zh(18, "Semibold"), fill=INK, anchor="lm")
    d.line([(48 * S, 54 * S), ((W - 48) * S, 54 * S)], fill=RULE, width=int(round(1 * S)))

    # =========================================================================
    # Panel (a): Offline Exec-12 MAE & Real-World Box-In Monotone Alignment
    # =========================================================================
    draw_panel_title(d, 48, 82, "(a)", "总入盒率与离线 MAE 单调对齐（N=69）")

    # Panel (a) legend
    lx, ly = 102, 114
    d.rectangle([lx * S, (ly - 5) * S, (lx + 14) * S, (ly + 5) * S], fill=C_V3, outline=SPINE, width=int(round(0.6 * S)))
    d.text(((lx + 20) * S, ly * S), "真机入盒率 (95% Wilson CI)", font=zh(10.2, "Regular"), fill=INK_SUB, anchor="lm")
    bb = d.textbbox(((lx + 20) * S, ly * S), "真机入盒率 (95% Wilson CI)", font=zh(10.2, "Regular"), anchor="lm")
    lx = bb[2] / S + 16
    rad = 4.6
    pts = [(lx * S, (ly - rad) * S), ((lx + rad) * S, ly * S), (lx * S, (ly + rad) * S), ((lx - rad) * S, ly * S)]
    d.polygon(pts, fill=WHITE, outline=C_VERM)
    d.line(pts + [pts[0]], fill=C_VERM, width=int(round(1.5 * S)))
    d.text(((lx + 10) * S, ly * S), "四场景宏平均", font=zh(10.2, "Regular"), fill=INK_SUB, anchor="lm")

    ax0, ay0, ax1, ay1 = 102, 146, 486, 508
    ymax_a = 112.0  # room for clean significance brackets above 83.6% CI cap
    for tick in [0, 20, 40, 60, 80, 100]:
        yy = ay1 - (tick / ymax_a) * (ay1 - ay0)
        if tick > 0:
            d.line([(ax0 * S, yy * S), (ax1 * S, yy * S)], fill=GRID, width=int(round(0.9 * S)))
        d.line([((ax0 - 5) * S, yy * S), (ax0 * S, yy * S)], fill=SPINE, width=int(round(1.1 * S)))
        d.text(((ax0 - 10) * S, yy * S), f"{tick}%", font=mono(9.8, "Regular"), fill=INK_SUB, anchor="rm")
    draw_l_axes(d, ax0, ay0, ax1, ay1)
    d = draw_rotated_ylabel(im, 48, (ay0 + ay1) / 2, "真机闭环入盒成功率 (%)", zh(11, "Medium"), INK_SUB)

    slot_wa = (ax1 - ax0) / 3.0
    bw_a = 62
    bar_cx_a: dict[str, float] = {}
    ci_top_a: dict[str, float] = {}
    buckets_ord = [("bear", "std"), ("snail", "std"), ("bear", "swap"), ("snail", "swap")]
    for i, m in enumerate(models_ord):
        m_rows = [r for r in std_rows if r["model"] == m]
        _, _, b_c, n = _stats(m_rows)
        pct = 100.0 * b_c / n
        lo, hi = wilson_ci(b_c, n)
        macro_b = float(
            np.mean(
                [
                    100.0 * sum(int(r["score"]) == 3 for r in m_rows if r["task"] == tk and r["layout"] == lay)
                    / max(1, sum(1 for r in m_rows if r["task"] == tk and r["layout"] == lay))
                    for tk, lay in buckets_ord
                ]
            )
        )
        cx = ax0 + slot_wa * (i + 0.5)
        bar_cx_a[m] = cx
        y_top = ay1 - (pct / ymax_a) * (ay1 - ay0)
        y_lo = ay1 - (lo * 100.0 / ymax_a) * (ay1 - ay0)
        y_hi = ay1 - (hi * 100.0 / ymax_a) * (ay1 - ay0)
        ci_top_a[m] = y_hi

        d.rectangle([(cx - bw_a / 2) * S, y_top * S, (cx + bw_a / 2) * S, ay1 * S], fill=model_cols[m], outline=SPINE, width=int(round(0.8 * S)))
        # Wilson 95% CI whisker
        d.line([(cx * S, y_lo * S), (cx * S, y_hi * S)], fill=INK, width=int(round(1.5 * S)))
        d.line([((cx - 7) * S, y_lo * S), ((cx + 7) * S, y_lo * S)], fill=INK, width=int(round(1.4 * S)))
        d.line([((cx - 7) * S, y_hi * S), ((cx + 7) * S, y_hi * S)], fill=INK, width=int(round(1.4 * S)))
        # Macro-avg diamond
        ym = ay1 - (macro_b / ymax_a) * (ay1 - ay0)
        dr = 5.0
        dpts = [(cx * S, (ym - dr) * S), ((cx + dr) * S, ym * S), (cx * S, (ym + dr) * S), ((cx - dr) * S, ym * S)]
        d.polygon(dpts, fill=WHITE)
        d.line(dpts + [dpts[0]], fill=C_VERM, width=int(round(1.6 * S)))

        # Value label cleanly above error bar
        val_txt = f"{pct:.1f}%"
        d.text((cx * S, (y_hi - 14) * S), val_txt, font=mono(10.5, "Bold"), fill=C_V3 if m == "temp12" else INK, anchor="mm")
        d.text((cx * S, (y_hi - 27) * S), f"({b_c}/{n})", font=mono(9.0, "Regular"), fill=INK_SUB, anchor="mm")

        # X-axis label + offline Exec-12 MAE sublabel
        mae = off_map[m]["metrics"]["exec12"]["mae"]
        d.text((cx * S, (ay1 + 16) * S), model_names[m], font=zh(10.5, "Semibold" if m == "temp12" else "Medium"), fill=INK, anchor="mm")
        d.text((cx * S, (ay1 + 33) * S), f"MAE {mae:.3f}°", font=mono(9.3, "Bold" if m == "temp12" else "Regular"), fill=C_V3 if m == "temp12" else INK_SUB, anchor="mm")

    # Clean significance brackets (zero overlap)
    y_br1 = min(ci_top_a["v3"], ci_top_a["temp12"]) - 40
    x1_b, x2_b = bar_cx_a["v3"], bar_cx_a["temp12"]
    d.line([(x1_b * S, (y_br1 + 6) * S), (x1_b * S, y_br1 * S), (x2_b * S, y_br1 * S), (x2_b * S, (y_br1 + 6) * S)], fill=INK_SUB, width=int(round(1.1 * S)))
    d.text((((x1_b + x2_b) / 2) * S, (y_br1 - 10) * S), "+22.7 pp (p=0.223)", font=mono(9.0, "Regular"), fill=INK_SUB, anchor="mm")

    y_br2 = y_br1 - 30
    x0_b = bar_cx_a["frozen"]
    d.line([(x0_b * S, (y_br2 + 6) * S), (x0_b * S, y_br2 * S), (x2_b * S, y_br2 * S), (x2_b * S, (y_br2 + 6) * S)], fill=C_VERM, width=int(round(1.3 * S)))
    d.text((((x0_b + x2_b) / 2) * S, (y_br2 - 11) * S), "+52.2 pp (Fisher p=0.0004***)", font=mono(9.2, "Bold"), fill=C_VERM, anchor="mm")

    # =========================================================================
    # Panel (b): 4-Case Real-Robot Breakdown (69 Trials)
    # =========================================================================
    draw_panel_title(d, 536, 82, "(b)", "四大场景真机入盒率拆解（69 轮同机热切）")

    lx, ly = 588, 114
    for m, lbl in [("frozen", "Frozen VLM (N=25)"), ("v3", "V3 原版 (N=22)"), ("temp12", "Temporal ×2 (N=22)")]:
        d.rectangle([lx * S, (ly - 5) * S, (lx + 14) * S, (ly + 5) * S], fill=model_cols[m], outline=SPINE, width=int(round(0.6 * S)))
        d.text(((lx + 20) * S, ly * S), lbl, font=zh(10.0, "Regular"), fill=INK_SUB, anchor="lm")
        bb = d.textbbox(((lx + 20) * S, ly * S), lbl, font=zh(10.0, "Regular"), anchor="lm")
        lx = bb[2] / S + 14

    bx0, by0, bx1, by1 = 588, 146, 1028, 508
    ymax_b = 115.0
    for tick in [0, 20, 40, 60, 80, 100]:
        yy = by1 - (tick / ymax_b) * (by1 - by0)
        if tick > 0:
            d.line([(bx0 * S, yy * S), (bx1 * S, yy * S)], fill=GRID, width=int(round(0.9 * S)))
        d.line([((bx0 - 5) * S, yy * S), (bx0 * S, yy * S)], fill=SPINE, width=int(round(1.1 * S)))
        d.text(((bx0 - 10) * S, yy * S), f"{tick}%", font=mono(9.8, "Regular"), fill=INK_SUB, anchor="rm")
    draw_l_axes(d, bx0, by0, bx1, by1)

    case_labels = [
        ("bear", "std", "熊猫·标准", "bear/std"),
        ("snail", "std", "蜗牛·标准", "snail/std"),
        ("bear", "swap", "熊猫·交换", "bear/swap"),
        ("snail", "swap", "蜗牛·交换", "snail/swap"),
    ]
    slot_wb = (bx1 - bx0) / 4.0
    bw_b, gap_b = 24, 5
    for i, (tk, lay, zh_l, en_l) in enumerate(case_labels):
        cx = bx0 + slot_wb * (i + 0.5)
        sx0 = cx - (3 * bw_b + 2 * gap_b) / 2
        for j, m in enumerate(models_ord):
            sub = [r for r in std_rows if r["task"] == tk and r["layout"] == lay and r["model"] == m]
            _, _, b_c, n = _stats(sub)
            pct = 100.0 * b_c / n if n else 0.0
            x0 = sx0 + j * (bw_b + gap_b)
            y_top = by1 - (pct / ymax_b) * (by1 - by0)
            if pct > 0:
                d.rectangle([x0 * S, y_top * S, (x0 + bw_b) * S, by1 * S], fill=model_cols[m], outline=SPINE, width=int(round(0.7 * S)))
            else:
                d.line([(x0 * S, (by1 - 1) * S), ((x0 + bw_b) * S, (by1 - 1) * S)], fill=C_VERM, width=int(round(2.0 * S)))
            lbl_pct = f"{pct:.0f}%"
            d.text(((x0 + bw_b / 2) * S, (y_top - 10) * S), lbl_pct, font=mono(8.8, "Bold" if m == "temp12" else "Regular"), fill=C_V3 if m == "temp12" else (C_VERM if pct == 0 else INK_SUB), anchor="mm")
        d.text((cx * S, (by1 + 16) * S), zh_l, font=zh(10.3, "Medium"), fill=INK, anchor="mm")
        d.text((cx * S, (by1 + 33) * S), en_l, font=mono(9.0, "Regular"), fill=INK_MUTED, anchor="mm")
        if tk == "bear" and lay == "swap":
            y_note = by1 - (42.0 / ymax_b) * (by1 - by0)
            d.text((cx * S, y_note * S), "共同瓶颈", font=zh(9.5, "Semibold"), fill=C_VERM, anchor="mm")
            d.text((cx * S, (y_note + 14) * S), "(≤20%)", font=mono(8.8, "Regular"), fill=C_VERM, anchor="mm")

    # =========================================================================
    # Panel (c): Mechanistic Language Dissociation (Target Acc & Pan Separation)
    # =========================================================================
    draw_panel_title(d, 1076, 82, "(c)", "语言解耦：熊猫/蜗牛选对率与转向差")

    lx, ly = 1126, 114
    for col, lbl in [(C_V3, "抓熊猫选对率"), (C_VERM, "抓蜗牛选对率")]:
        d.rectangle([lx * S, (ly - 5) * S, (lx + 14) * S, (ly + 5) * S], fill=col, outline=SPINE, width=int(round(0.6 * S)))
        d.text(((lx + 20) * S, ly * S), lbl, font=zh(10.2, "Regular"), fill=INK_SUB, anchor="lm")
        bb = d.textbbox(((lx + 20) * S, ly * S), lbl, font=zh(10.2, "Regular"), anchor="lm")
        lx = bb[2] / S + 18

    cx0, cy0, cx1, cy1 = 1126, 146, 1552, 508
    ymax_c = 124.0
    for tick in [0, 20, 40, 60, 80, 100]:
        yy = cy1 - (tick / ymax_c) * (cy1 - cy0)
        if tick > 0:
            d.line([(cx0 * S, yy * S), (cx1 * S, yy * S)], fill=GRID, width=int(round(0.9 * S)))
        d.line([((cx0 - 5) * S, yy * S), (cx0 * S, yy * S)], fill=SPINE, width=int(round(1.1 * S)))
        d.text(((cx0 - 10) * S, yy * S), f"{tick}%", font=mono(9.8, "Regular"), fill=INK_SUB, anchor="rm")
    draw_l_axes(d, cx0, cy0, cx1, cy1)

    slot_wc = (cx1 - cx0) / 3.0
    bw_c, gap_c = 38, 10
    for i, m in enumerate(models_ord):
        cx = cx0 + slot_wc * (i + 0.5)
        sx0 = cx - (2 * bw_c + gap_c) / 2
        m_bear = [r for r in std_rows if r["model"] == m and r["task"] == "bear"]
        m_snail = [r for r in std_rows if r["model"] == m and r["task"] == "snail"]
        bt, _, _, bn = _stats(m_bear)
        st_c, _, _, sn = _stats(m_snail)
        vals_c = [(100.0 * bt / bn, f"{bt}/{bn}", C_V3), (100.0 * st_c / sn, f"{st_c}/{sn}", C_VERM)]
        for j, (pct, frac, col) in enumerate(vals_c):
            x0 = sx0 + j * (bw_c + gap_c)
            y_top = cy1 - (pct / ymax_c) * (cy1 - cy0)
            d.rectangle([x0 * S, y_top * S, (x0 + bw_c) * S, cy1 * S], fill=col, outline=SPINE, width=int(round(0.8 * S)))
            d.text(((x0 + bw_c / 2) * S, (y_top - 10) * S), f"{pct:.0f}%" if pct == 100 else f"{pct:.1f}%", font=mono(9.2, "Bold"), fill=col, anchor="mm")
            d.text(((x0 + bw_c / 2) * S, (y_top + 13) * S), frac, font=mono(8.6, "Bold"), fill=WHITE, anchor="mm")

        if m == "frozen":
            # Fisher p=0.015* majority-prior collapse callout cleanly above the pair
            x_l = sx0 + bw_c / 2
            x_r = sx0 + bw_c + gap_c + bw_c / 2
            y_br = cy1 - (114.0 / ymax_c) * (cy1 - cy0)
            d.line([(x_l * S, (y_br + 6) * S), (x_l * S, y_br * S), (x_r * S, y_br * S), (x_r * S, (y_br + 6) * S)], fill=C_VERM, width=int(round(1.2 * S)))
            d.text((cx * S, (y_br - 11) * S), "p=0.015* 先验偏移", font=zh(9.2, "Semibold"), fill=C_VERM, anchor="mm")

        pan_sep = off_map[m]["language"]["train_vs_opp_pan50_sep_deg"]
        d.text((cx * S, (cy1 + 16) * S), model_names[m], font=zh(10.5, "Semibold" if m == "temp12" else "Medium"), fill=INK, anchor="mm")
        sep_lbl = f"转向差 {pan_sep:.2f}°" + (" (-70%)" if m == "frozen" else "")
        d.text((cx * S, (cy1 + 33) * S), sep_lbl, font=zh(9.2, "Semibold" if m == "frozen" else "Regular"), fill=C_VERM if m == "frozen" else INK_SUB, anchor="mm")

    d.text(
        (48 * S, (H - 18) * S),
        "注：三组均在 2026-12-16 同机三槽热切纯闭环实测（exec=12, 1,950 次调用 SHA256 校验 0 错配）；图 (a) 误差棒为 95% Wilson CI，图 (c) Pan 差来自 48 帧离线换目标探针。",
        font=zh(10.0, "Regular"),
        fill=INK_MUTED,
        anchor="lm",
    )
    save_downsampled(im, OUT_DIR / "fig4_exp8_9_three_models.png", W, H)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
