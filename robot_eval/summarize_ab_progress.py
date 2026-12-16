#!/usr/bin/env python3
"""Compact real-time progress table for v3_vs_v0_cl closed-loop A/B test."""
import json
import os
from pathlib import Path
import numpy as np

BASE = Path(str(Path(os.environ.get("SO101_WORK_DIR", ".")) / "pi05_eval_logs"))
ER = BASE / "eval_results.jsonl"

rows = [json.loads(l) for l in ER.read_text(encoding="utf-8").splitlines() if l.strip()]
by_dir = {}
for r in rows:
    if r.get("eval_tag") != "v3_vs_v0_cl":
        continue
    rd = r.get("run_dir") or r.get("timestamp")
    by_dir[rd] = r

recs = list(by_dir.values())


def get_score(r):
    oc = r.get("outcome")
    if isinstance(oc, dict) and oc.get("score") is not None:
        return int(oc["score"])
    return None


def get_note(r):
    oc = r.get("outcome")
    return (oc.get("note") or "") if isinstance(oc, dict) else ""


def startup_steps(run_dir_name: str):
    evf = BASE / run_dir_name / "events.jsonl"
    if not evf.exists():
        return None
    evs = [json.loads(l) for l in evf.read_text().splitlines() if l.strip()]
    steps = [e for e in evs if e.get("event") == "step" and "cur_state" in e]
    if not steps:
        return None
    s0 = np.array(steps[0]["cur_state"][:5], dtype=float)
    for idx, st in enumerate(steps):
        if np.max(np.abs(np.array(st["cur_state"][:5], dtype=float) - s0)) >= 10.0:
            return idx
    return len(steps)


def norm_model(r):
    ml = (r.get("model_label") or r.get("model_slot") or "").lower()
    if "v3" in ml or "024395" in str(r.get("ckpt", "")):
        return "V3"
    if "v0" in ml or "021505" in str(r.get("ckpt", "")):
        return "V0"
    return ml or "UNK"


graded = [r for r in recs if get_score(r) is not None]
ungraded = [r for r in recs if get_score(r) is None]

print(f"TOTAL_RECORDS={len(recs)} GRADED={len(graded)} UNGRADED={len(ungraded)}")
if ungraded:
    for r in ungraded:
        print(f"  [UNGRADED] {r.get('run_dir')} {norm_model(r)} {r.get('task_key')}/{r.get('layout')} rounds={r.get('rounds_done')}")

buckets = [("bear", "std"), ("bear", "swap"), ("snail", "swap"), ("snail", "std")]
print("\nBUCKET    | MODEL | N  | TGT(>=1)  | GRASP(>=2) | BOX(=3)   | START_MED | STALL>=30 | SCORES")
for tk, lay in buckets:
    for m in ("V3", "V0"):
        sub = [r for r in graded if r.get("task_key") == tk and r.get("layout") == lay and norm_model(r) == m]
        if not sub:
            continue
        sc = [get_score(r) for r in sub]
        n = len(sc)
        tgt = sum(x >= 1 for x in sc)
        grp = sum(x >= 2 for x in sc)
        box = sum(x >= 3 for x in sc)
        st_list = [startup_steps(r["run_dir"]) for r in sub if r.get("run_dir")]
        st_list = [x for x in st_list if x is not None]
        med = f"{np.median(st_list):.1f}" if st_list else "-"
        stl = sum(x >= 30 for x in st_list)
        print(f"{tk}/{lay:4s} | {m:5s} | {n:2d} | {tgt}/{n} ({100*tgt/n:3.0f}%) | {grp}/{n} ({100*grp/n:3.0f}%)  | {box}/{n} ({100*box/n:3.0f}%) | {med:9s} | {stl}/{n}       | {sc}")

print("\nOVERALL:")
for m in ("V3", "V0"):
    sub = [r for r in graded if norm_model(r) == m]
    if not sub:
        continue
    sc = [get_score(r) for r in sub]
    n = len(sc)
    tgt = sum(x >= 1 for x in sc)
    grp = sum(x >= 2 for x in sc)
    box = sum(x >= 3 for x in sc)
    st_list = [startup_steps(r["run_dir"]) for r in sub if r.get("run_dir")]
    st_list = [x for x in st_list if x is not None]
    med = f"{np.median(st_list):.1f}" if st_list else "-"
    mean = f"{np.mean(st_list):.1f}" if st_list else "-"
    stl = sum(x >= 30 for x in st_list)
    print(f"  {m}: N={n} | tgt={tgt}/{n} ({100*tgt/n:.1f}%) | grasp={grp}/{n} ({100*grp/n:.1f}%) | box={box}/{n} ({100*box/n:.1f}%) | start_med={med} mean={mean} stall>=30={stl}/{n}")

# Check rot-tagged subset if any
rot_sub = [r for r in graded if "rot" in get_note(r).lower()]
if rot_sub:
    print(f"\nROT_SUBSET (note contains 'rot', N={len(rot_sub)}):")
    for m in ("V3", "V0"):
        sub = [r for r in rot_sub if norm_model(r) == m]
        if not sub:
            continue
        sc = [get_score(r) for r in sub]
        n = len(sc)
        print(f"  {m}: N={n} | grasp={sum(x>=2 for x in sc)}/{n} | box={sum(x>=3 for x in sc)}/{n} | scores={sc}")

if recs:
    print("\nLATEST 4:")
    for r in recs[-4:]:
        st = startup_steps(r["run_dir"]) if r.get("run_dir") else None
        print(f"  {r.get('timestamp')} | {norm_model(r)} | {r.get('task_key')}/{r.get('layout')} | score={get_score(r)} | start={st} | note={get_note(r)!r}")
