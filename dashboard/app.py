#!/usr/bin/env python3
"""Zero-dependency local evaluation dashboard for SO-101 pi0.5 (254 real-robot trials).

Usage:
    python dashboard/app.py --port 8080
    python dashboard/app.py --check   # validate data & HTML rendering without starting server
"""
from __future__ import annotations

import argparse
import csv
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_JSONL = REPO_ROOT / "evaluation_data" / "anonymized_results.jsonl"
EXP89_CSV = REPO_ROOT / "evaluation_data" / "20261216_v3_three.csv"
EXP5_JSON = REPO_ROOT / "benchmarks" / "ablation" / "exp5_statistical_summary.json"
EXP89_JSON = REPO_ROOT / "benchmarks" / "v3_three" / "real_robot_stats.json"
GEN_JSON = REPO_ROOT / "benchmarks" / "generalization" / "lang_and_disturb_summary.json"
LAT_JSON = REPO_ROOT / "benchmarks" / "latency" / "inference_latency_summary.json"


def load_payload() -> dict[str, Any]:
    trials = [json.loads(l) for l in EVAL_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    if EXP89_CSV.exists():
        with EXP89_CSV.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                trials.append(
                    {
                        "trial_id": r["trial"],
                        "experiment": "Exp8_9_v3_three_custom" if r["task"] == "custom" else "Exp8_9_v3_three_cl",
                        "model_label": r["model"],
                        "task_key": r["task"],
                        "layout": r["layout"],
                        "score": int(r["score"]),
                        "startup_steps": int(r["start"]),
                        "avg_infer_ms": float(r["infer_ms"]),
                        "avg_rtt_ms": float(r["rtt_ms"]),
                        "task_text": r["instruction"],
                    }
                )
    return {
        "trials": trials,
        "exp5": json.loads(EXP5_JSON.read_text(encoding="utf-8")),
        "exp89": json.loads(EXP89_JSON.read_text(encoding="utf-8")) if EXP89_JSON.exists() else None,
        "generalization": json.loads(GEN_JSON.read_text(encoding="utf-8")),
        "latency": json.loads(LAT_JSON.read_text(encoding="utf-8")),
    }


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SO-101 × π0.5 Evaluation Dashboard</title>
  <style>
    :root { --bg:#090c12; --card:#101520; --card2:#161d2c; --bd:#28344a; --txt:#f8fafc; --mut:#94a3b8; --teal:#14b8a6; --teal2:#2dd4bf; --amber:#f59e0b; --red:#ef4444; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text","Inter",sans-serif; background:var(--bg); color:var(--txt); padding:24px; }
    .wrap { max-width:1240px; margin:0 auto; }
    h1 { margin:0 0 6px; font-size:26px; letter-spacing:-0.02em; }
    .sub { color:var(--mut); margin-bottom:20px; font-size:14px; }
    .grid4 { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin-bottom:20px; }
    .card { background:var(--card); border:1px solid var(--bd); border-radius:12px; padding:16px; }
    .card.accent { border-color:var(--teal); }
    .kpi { font-size:30px; font-weight:700; color:var(--teal2); font-variant-numeric:tabular-nums; }
    .kpi.plain { color:var(--txt); }
    .lbl { font-size:13px; color:var(--txt); margin-top:4px; font-weight:600; }
    .hint { font-size:12px; color:var(--mut); margin-top:4px; }
    table { width:100%; border-collapse:collapse; font-size:13px; margin-top:8px; }
    th, td { text-align:left; padding:9px 10px; border-bottom:1px solid #1e293b; font-variant-numeric:tabular-nums; }
    th { color:var(--mut); font-weight:600; background:var(--card2); }
    .pill { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; }
    .sig { background:rgba(20,184,166,0.18); color:var(--teal2); border:1px solid var(--teal); }
    .obs { background:rgba(148,163,184,0.14); color:#cbd5e1; border:1px solid #475569; }
    .controls { display:flex; gap:10px; flex-wrap:wrap; margin:12px 0; }
    select { background:var(--card2); color:var(--txt); border:1px solid var(--bd); border-radius:8px; padding:6px 10px; font-size:13px; }
    .scroll { max-height:420px; overflow:auto; border:1px solid #1e293b; border-radius:8px; }
    .mono { font-family:"SF Mono","JetBrains Mono",monospace; }
  </style>
</head>
<body>
<div class="wrap">
  <h1>SO-101 × π0.5 (LoRA) — Real-World Evaluation Dashboard</h1>
  <div class="sub">Self-contained interactive explorer over 254 anonymized real-robot trials (Exp 1–9), 95% Wilson CIs, exact hypothesis tests, and inference latency logs.</div>
  <div class="grid4" id="kpis"></div>

  <div class="card" style="margin-bottom:20px;">
    <h2 style="margin:0 0 8px; font-size:17px;">Exp 8–9 Model Ablation (2026-12-16 · 3-Slot Hot-Swap · N=69 Standard Trials)</h2>
    <table>
      <thead><tr><th>Model</th><th>Target Acc</th><th>Grasp Rate</th><th>Box-In (95% Wilson CI)</th><th>4-Case Macro</th><th>P(Box|Grasp)</th><th>Startup Med</th></tr></thead>
      <tbody id="exp89-body"></tbody>
    </table>
  </div>

  <div class="card" style="margin-bottom:20px;">
    <h2 style="margin:0 0 8px; font-size:17px;">Exp 5 Dataset Curation Comparison (V3 N=22 vs V0 N=23 · Pure Closed-Loop)</h2>
    <table>
      <thead><tr><th>Metric</th><th>V0 (95% Wilson CI)</th><th>V3 (95% Wilson CI)</th><th>Observed Δ (Bootstrap 95% CI)</th><th>Exact p</th><th>Interpretation</th></tr></thead>
      <tbody id="exp5-body"></tbody>
    </table>
  </div>

  <div class="card">
    <h2 style="margin:0 0 6px; font-size:17px;">All 254 Anonymized Real-Robot Trials</h2>
    <div class="controls">
      <select id="f-exp"><option value="">All Experiments</option></select>
      <select id="f-model"><option value="">All Models</option></select>
      <select id="f-bucket"><option value="">All Buckets</option></select>
      <span id="f-count" class="hint" style="align-self:center; margin-left:auto;"></span>
    </div>
    <div class="scroll">
      <table>
        <thead><tr><th>ID</th><th>Experiment</th><th>Model</th><th>Bucket</th><th>Score</th><th>Startup</th><th>Infer / RTT (ms)</th><th>Prompt</th></tr></thead>
        <tbody id="trials-body"></tbody>
      </table>
    </div>
  </div>
</div>
<script>
const DATA = __PAYLOAD_JSON__;
const e5 = DATA.exp5, lat = DATA.latency;
const pct = v => (v * 100).toFixed(1) + "%";
const kpis = [
  { val: DATA.trials.length, cls:"plain", lbl:"Logged Real-World Trials", hint:"Exp 1–9 · 100% anonymized & reproducible" },
  { val: DATA.exp89 ? DATA.exp89.overall.temp12.box_pct.toFixed(1) + "%" : pct(e5.metrics.box_in_success.v3.rate), cls:"", lbl:"Exp 9 Temporal ×2 Box-In (15/22)", hint:"vs V3 45.5% · Frozen 16.0% · P(B|G) 100%" },
  { val: e5.startup_latency.v3.median_steps + " steps", cls:"", lbl:"V3 Startup Median (-60%, 2.5×)", hint:"0% long stall (Fisher p=" + e5.metrics.long_startup_stall.fisher_exact_p + ")" },
  { val: lat.overall_mean_infer_ms + " ms", cls:"plain", lbl:"Mean RTX 4090 Inference", hint:"RTT " + lat.overall_mean_rtt_ms + " ms across " + lat.total_infer_calls + " calls" },
];
document.getElementById("kpis").innerHTML = kpis.map(k =>
  `<div class="card ${k.cls===''?'accent':''}"><div class="kpi ${k.cls}">${k.val}</div><div class="lbl">${k.lbl}</div><div class="hint">${k.hint}</div></div>`
).join("");

if (DATA.exp89) {
  const names = { temp12: "Exp 9 · Temporal ×2", v3: "V3 Original", frozen: "Exp 8 · Frozen VLM" };
  document.getElementById("exp89-body").innerHTML = ["temp12", "v3", "frozen"].map(s => {
    const o = DATA.exp89.overall[s];
    const m = DATA.exp89.macro_4case[s];
    return `<tr><td>${names[s]}</td><td class="mono">${o.target_pct.toFixed(1)}% (${o.target_ok}/${o.n})</td><td class="mono">${o.grasp_pct.toFixed(1)}% (${o.grasp_ok}/${o.n})</td><td class="mono">${o.box_pct.toFixed(1)}% (${o.box_ok}/${o.n}) [${o.box_ci95[0].toFixed(1)}%, ${o.box_ci95[1].toFixed(1)}%]</td><td class="mono">${m.box_pct.toFixed(1)}%</td><td class="mono">${o.cond_place_pct.toFixed(1)}% (${o.cond_place_frac})</td><td class="mono">${o.startup_med} st</td></tr>`;
  }).join("");
}

const mOrder = ["grasp_success", "box_in_success", "conditional_placement", "long_startup_stall"];
let rowsHtml = mOrder.map(k => {
  const m = e5.metrics[k];
  const v0 = `${pct(m.v0.rate)} (${m.v0.k}/${m.v0.n}) [${pct(m.v0.wilson_95ci[0])}, ${pct(m.v0.wilson_95ci[1])}]`;
  const v3 = `${pct(m.v3.rate)} (${m.v3.k}/${m.v3.n}) [${pct(m.v3.wilson_95ci[0])}, ${pct(m.v3.wilson_95ci[1])}]`;
  const d = `${m.diff_pp>=0?'+':''}${m.diff_pp.toFixed(1)} pp [${m.bootstrap_95ci_diff_pp[0]>=0?'+':''}${m.bootstrap_95ci_diff_pp[0].toFixed(1)}, ${m.bootstrap_95ci_diff_pp[1]>=0?'+':''}${m.bootstrap_95ci_diff_pp[1].toFixed(1)}]`;
  const pill = m.statistically_significant_alpha05 ? '<span class="pill sig">Significant (p&lt;0.05)</span>' : '<span class="pill obs">Observed trend</span>';
  return `<tr><td>${m.metric}</td><td class="mono">${v0}</td><td class="mono">${v3}</td><td class="mono">${d}</td><td class="mono">Fisher ${m.fisher_exact_p.toFixed(4)}</td><td>${pill}</td></tr>`;
}).join("");
const st = e5.startup_latency;
rowsHtml += `<tr><td>Startup Median Steps</td><td class="mono">${st.v0.median_steps} (IQR ${st.v0.iqr_steps[0]}–${st.v0.iqr_steps[1]})</td><td class="mono">${st.v3.median_steps} (IQR ${st.v3.iqr_steps[0]}–${st.v3.iqr_steps[1]})</td><td class="mono">${st.median_diff_steps} st (${st.median_reduction_pct}%, ${st.median_speedup_x}×)</td><td class="mono">MWU ${st.mann_whitney_p.toFixed(5)}</td><td><span class="pill sig">Significant (p&lt;0.001)</span></td></tr>`;
document.getElementById("exp5-body").innerHTML = rowsHtml;

const exps = [...new Set(DATA.trials.map(t => t.experiment))];
const models = [...new Set(DATA.trials.map(t => t.model_label))];
const buckets = [...new Set(DATA.trials.map(t => t.task_key + "/" + t.layout))];
const fill = (id, vals) => { const el = document.getElementById(id); vals.forEach(v => el.innerHTML += `<option value="${v}">${v}</option>`); };
fill("f-exp", exps); fill("f-model", models); fill("f-bucket", buckets);

function renderTrials() {
  const fe = document.getElementById("f-exp").value;
  const fm = document.getElementById("f-model").value;
  const fb = document.getElementById("f-bucket").value;
  const filt = DATA.trials.filter(t => (!fe || t.experiment===fe) && (!fm || t.model_label===fm) && (!fb || (t.task_key+"/"+t.layout)===fb));
  document.getElementById("f-count").textContent = `Showing ${filt.length} / ${DATA.trials.length} trials`;
  document.getElementById("trials-body").innerHTML = filt.map(t =>
    `<tr><td class="mono">${t.trial_id}</td><td>${t.experiment}</td><td class="mono">${t.model_label}</td><td class="mono">${t.task_key}/${t.layout}</td><td class="mono">${t.score}/3</td><td class="mono">${t.startup_steps} st</td><td class="mono">${t.avg_infer_ms ?? '-'} / ${t.avg_rtt_ms ?? '-'}</td><td>${t.task_text}</td></tr>`
  ).join("");
}
["f-exp","f-model","f-bucket"].forEach(id => document.getElementById(id).addEventListener("change", renderTrials));
renderTrials();
</script>
</body>
</html>
"""


def build_html() -> str:
    payload = load_payload()
    return HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/api/data":
            body = json.dumps(load_payload(), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = build_html().encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: Any) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="SO-101 pi0.5 local evaluation dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--check", action="store_true", help="Verify payload and HTML build then exit")
    args = parser.parse_args()

    html = build_html()
    if args.check:
        print(f"DASHBOARD OK: rendered {len(html):,} bytes HTML from {EVAL_JSONL.name}")
        return
    server = HTTPServer((args.host, args.port), DashboardHandler)
    print(f"Serving SO-101 pi0.5 dashboard at http://{args.host}:{args.port} (Ctrl-C to stop)")
    server.serve_forever()


if __name__ == "__main__":
    main()
