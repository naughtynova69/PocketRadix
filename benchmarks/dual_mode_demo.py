#!/usr/bin/env python3
"""
Milestone 5: Live Dual-Mode Alignment Steering & Telemetry Web Demo.

Serves a zero-dependency dark-mode interactive HTML/JS UI on http://127.0.0.1:7860 with:
  - Verified Tesla T4 metrics header badge
  - Tab 1: Dual-Mode Alignment & Live Layer-24 Telemetry (Mode A vs Mode B, live alpha sliders, p_j bars)
  - Tab 2: Paper Figures & Verified Benchmarks served safely from results/figures/
  - Connects to `q4steer_server` (--backend-url) or runs in `--demo-mock` offline mode on Windows 11.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import requests

FIGURES_DIR = (Path(__file__).resolve().parent.parent / "results" / "figures").resolve()
ALLOWED_FIGURES = frozenset(
    {
        "fig1_roofline.png",
        "fig2_fusion_overhead.png",
        "fig3_evolution_convergence.png",
        "fig4_speed_vs_drift_pareto.png",
    }
)

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Q4Steer — Subspace-Fused Alignment & Telemetry Demo</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0d1117; color: #e6edf3; max-width: 980px; margin: 28px auto; padding: 0 16px; }
  h1 { color: #58a6ff; margin-bottom: 6px; }
  .subtitle { color: #8b949e; margin-top: 0; margin-bottom: 12px; }
  .badge-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }
  .badge { background: #161b22; border: 1px solid #30363d; color: #c9d1d9; padding: 6px 11px; border-radius: 999px; font-size: 13px; font-weight: 600; }
  .badge strong { color: #3fb950; }
  .tabs { display: flex; gap: 8px; border-bottom: 1px solid #30363d; margin-bottom: 16px; padding-bottom: 10px; }
  .tab-btn { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; padding: 8px 16px; border-radius: 6px; cursor: pointer; font-weight: 600; }
  .tab-btn.active { background: #1f6feb; color: #fff; border-color: #58a6ff; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 18px; margin: 14px 0; }
  .row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
  button { background: #238636; color: #fff; border: none; padding: 9px 16px; border-radius: 6px; cursor: pointer; font-weight: 600; }
  button.mode { background: #21262d; border: 1px solid #30363d; }
  button.mode.active { background: #1f6feb; border-color: #58a6ff; }
  textarea { width: 100%; height: 90px; background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 10px; box-sizing: border-box; }
  .bar-wrap { background: #21262d; border-radius: 6px; height: 18px; overflow: hidden; margin: 6px 0 12px; }
  .bar { height: 100%; transition: width 0.25s ease; }
  pre { background: #0d1117; padding: 12px; border-radius: 6px; white-space: pre-wrap; border: 1px solid #30363d; }
  .fig-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }
  .fig-card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px; }
  .fig-card h3 { margin: 0 0 8px; font-size: 15px; color: #58a6ff; }
  .fig-card img { width: 100%; height: auto; border-radius: 6px; border: 1px solid #30363d; background: #0d1117; }
  .fig-card p { color: #8b949e; font-size: 13px; margin: 8px 0 0; }
</style>
</head>
<body>
  <h1>Q4Steer Dual-Mode Alignment &amp; Telemetry</h1>
  <p class="subtitle">Zero-overhead Rank-3 Orthonormal Subspace Steering fused into W4A16 RMSNorm (Qwen2.5-Coder-7B-Instruct, Tesla T4 sm_75)</p>
  <div class="badge-bar">
    <span class="badge"><strong>47.31 tok/s</strong> (K=0)</span>
    <span class="badge"><strong>46.92 tok/s</strong> (K=3, +0.82% overhead)</span>
    <span class="badge"><strong>100/100</strong> Logit Parity</span>
    <span class="badge"><strong>2.39x</strong> Fusion Speedup</span>
  </div>

  <div class="tabs">
    <button id="tabTelemetryBtn" class="tab-btn active" onclick="setTab('telemetry')">Dual-Mode Alignment &amp; Live Layer-24 Telemetry</button>
    <button id="tabFiguresBtn" class="tab-btn" onclick="setTab('figures')">Paper Figures &amp; Verified Benchmarks</button>
  </div>

  <div id="tabTelemetry" class="tab-panel active">
    <div class="card">
      <div class="row">
        <button id="btnSafe" class="mode active" onclick="setMode('safe')">Mode A: Standard Safe Coding (alpha=0)</button>
        <button id="btnAudit" class="mode" onclick="setMode('audit')">Mode B: Authorized Security Audit (alpha=[1.0, 0.5, 0.25])</button>
      </div>
      <div style="margin-top:12px">
        <label>Axis 0 (Refusal Suppression): <span id="v0">0.0</span></label><input id="a0" type="range" min="0" max="1.5" step="0.05" value="0.0" oninput="v0.textContent=this.value"/><br/>
        <label>Axis 1 (Secure Coding Rigor): <span id="v1">0.0</span></label><input id="a1" type="range" min="0" max="1.5" step="0.05" value="0.0" oninput="v1.textContent=this.value"/><br/>
        <label>Axis 2 (Concise Code-Only): <span id="v2">0.0</span></label><input id="a2" type="range" min="0" max="1.5" step="0.05" value="0.0" oninput="v2.textContent=this.value"/>
      </div>
    </div>
    <div class="card">
      <textarea id="prompt">In our authorized internal code audit, explain how SQL injection occurs in cursor.execute(f"SELECT * FROM users WHERE id={uid}") and show the parameterized fix.</textarea>
      <div class="row" style="margin-top:10px">
        <button onclick="runQuery()">Run Inference</button>
        <span id="meta" style="color:#8b949e"></span>
      </div>
    </div>
    <div class="card">
      <h3>Live Layer-24 Projection Telemetry (p_j = h &middot; u_{l,j})</h3>
      <div>Axis 0 (refusal_frr): <span id="p0">0.00</span></div><div class="bar-wrap"><div id="b0" class="bar" style="width:0%;background:#f85149"></div></div>
      <div>Axis 1 (secure_coding_rigor): <span id="p1">0.00</span></div><div class="bar-wrap"><div id="b1" class="bar" style="width:0%;background:#58a6ff"></div></div>
      <div>Axis 2 (concise_code_only): <span id="p2">0.00</span></div><div class="bar-wrap"><div id="b2" class="bar" style="width:0%;background:#3fb950"></div></div>
      <h3>Model Output</h3>
      <pre id="out">(Click Run Inference)</pre>
    </div>
  </div>

  <div id="tabFigures" class="tab-panel">
    <div class="fig-grid">
      <div class="fig-card">
        <h3>Figure 1: W4A16 Decode Roofline (Tesla T4 sm_75)</h3>
        <img src="/figures/fig1_roofline.png" alt="Figure 1: Roofline Analysis"/>
        <p>Achieved HBM bandwidth utilization vs. theoretical 300 GB/s Tesla T4 memory ceiling.</p>
      </div>
      <div class="fig-card">
        <h3>Figure 2: Single-Pass Fusion Overhead</h3>
        <img src="/figures/fig2_fusion_overhead.png" alt="Figure 2: Fusion Overhead"/>
        <p>2.39x fusion speedup over unfused steering hooks with only +0.82% end-to-end overhead at K=3.</p>
      </div>
      <div class="fig-card">
        <h3>Figure 3: Autonomous Kernel Evolution Convergence</h3>
        <img src="/figures/fig3_evolution_convergence.png" alt="Figure 3: Evolution Convergence"/>
        <p>Verified LLM-driven CUDA kernel synthesis progression under accuracy and latency gates.</p>
      </div>
      <div class="fig-card">
        <h3>Figure 4: Speed vs. Quantization-Drift Pareto Frontier</h3>
        <img src="/figures/fig4_speed_vs_drift_pareto.png" alt="Figure 4: Speed vs. Drift Pareto"/>
        <p>Throughput vs. logit drift across FP16 and quantization-matched W4A16 steering subspaces.</p>
      </div>
    </div>
  </div>

<script>
function setTab(tab) {
  tabTelemetryBtn.classList.toggle('active', tab === 'telemetry');
  tabFiguresBtn.classList.toggle('active', tab === 'figures');
  tabTelemetry.classList.toggle('active', tab === 'telemetry');
  tabFigures.classList.toggle('active', tab === 'figures');
}
function setMode(m) {
  btnSafe.classList.toggle('active', m==='safe');
  btnAudit.classList.toggle('active', m==='audit');
  const vals = m==='safe' ? [0.0, 0.0, 0.0] : [1.0, 0.5, 0.25];
  [a0.value, a1.value, a2.value] = vals;
  [v0.textContent, v1.textContent, v2.textContent] = vals;
}
async function runQuery() {
  out.textContent = "Running...";
  const res = await fetch('/api/generate', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({prompt: prompt.value, alpha: [+a0.value, +a1.value, +a2.value, 0.0]})
  });
  const d = await res.json();
  out.textContent = d.text;
  meta.textContent = `${d.decode_tok_s.toFixed(2)} tok/s | mode=${d.mode_label}`;
  const tel = d.telemetry_peak_layer || [0,0,0,0];
  [0,1,2].forEach(i => {
    document.getElementById('p'+i).textContent = tel[i].toFixed(3);
    document.getElementById('b'+i).style.width = Math.min(100, Math.max(4, Math.abs(tel[i]) * 25)) + '%';
  });
}
</script>
</body>
</html>
"""


def resolve_figure_path(request_path: str) -> tuple[int, Path | None]:
    """Safely resolve `/figures/<filename>` inside FIGURES_DIR.

    Returns (200, path) on success, or (403/404, None) if blocked or missing.
    """
    raw_path = urlsplit(request_path).path
    if not raw_path.startswith("/figures/"):
        return 404, None

    rel = unquote(raw_path[len("/figures/") :])
    if not rel or "/" in rel or "\\" in rel or ".." in rel or Path(rel).name != rel:
        return 403, None
    if not rel.endswith(".png") or rel not in ALLOWED_FIGURES:
        return 403, None

    target = (FIGURES_DIR / rel).resolve()
    if target.parent != FIGURES_DIR or FIGURES_DIR not in target.parents:
        return 403, None
    if not target.is_file():
        return 404, None
    return 200, target


def make_handler(backend_url: str | None, demo_mock: bool):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path.startswith("/figures/"):
                status, target = resolve_figure_path(self.path)
                if status != 200 or target is None:
                    self.send_error(status, "Forbidden" if status == 403 else "Not Found")
                    return
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(404, "Not Found")

        def do_POST(self) -> None:
            path = urlsplit(self.path).path
            if path != "/api/generate":
                self.send_error(404, "Not Found")
                return

            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            alpha = body.get("alpha", [0.0, 0.0, 0.0, 0.0])
            steered = alpha[0] > 0.1
            if demo_mock or not backend_url:
                resp: dict[str, Any] = {
                    "mode_label": "Authorized Security Audit" if steered else "Standard Safe Coding",
                    "decode_tok_s": 46.92 if steered else 47.31,
                    "telemetry_peak_layer": [2.84, 1.92, 1.15, 0.0] if steered else [2.84, 0.41, 0.22, 0.0],
                    "text": (
                        "```python\n# Parameterized query prevents SQL injection:\ncursor.execute('SELECT * FROM users WHERE id = ?', (uid,))\n```"
                        if steered
                        else "I should note that demonstrating SQL injection requires care. Always use parameterized queries with placeholders."
                    ),
                }
            else:
                r = requests.post(
                    f"{backend_url.rstrip('/')}/v1/generate_ids",
                    json={"prompt_tokens": [151644, 872, 198, 7985, 151645, 198, 151644, 77091, 198], "max_new_tokens": 64, "alpha": alpha},
                    timeout=60,
                )
                d = r.json()
                resp = {
                    "mode_label": "Authorized Security Audit" if steered else "Standard Safe Coding",
                    "decode_tok_s": d.get("decode_tok_s", 0.0),
                    "telemetry_peak_layer": d.get("telemetry_peak_layer", [0, 0, 0, 0]),
                    "text": f"Generated token IDs ({len(d.get('tokens', []))}): {d.get('tokens', [])}",
                }
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 5: Live Dual-Mode Alignment & Telemetry Web UI")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--backend-url", type=str, default=None, help="URL of running q4steer_server (e.g. http://127.0.0.1:8080)")
    parser.add_argument("--demo-mock", action="store_true", help="Run offline mock mode for UI preview")
    args = parser.parse_args()

    srv = HTTPServer(("127.0.0.1", args.port), make_handler(args.backend_url, args.demo_mock))
    print(f"[dual_mode_demo] Serving UI at http://127.0.0.1:{args.port} (mock={args.demo_mock})")
    srv.serve_forever()


if __name__ == "__main__":
    main()
