#!/usr/bin/env python3
"""
Milestone 5: Live Dual-Mode Alignment Steering & Telemetry Web Demo.

Serves a zero-dependency dark-mode interactive HTML/JS UI on http://127.0.0.1:7860 with:
  - Dual-Mode Toggle: Standard Safe Coding (alpha=[0,0,0,0]) vs Authorized Security Audit (alpha=[1.0,0.5,0.25,0.0])
  - Live per-axis alpha sliders
  - Real-time projection telemetry p_j bars (refusal_frr, secure_coding_rigor, concise_code_only)
  - Connects to `q4steer_server` (--backend-url) or runs in `--demo-mock` offline mode on Windows 11.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import requests

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Q4Steer — Subspace-Fused Alignment & Telemetry Demo</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0d1117; color: #e6edf3; max-width: 900px; margin: 32px auto; padding: 0 16px; }
  h1 { color: #58a6ff; margin-bottom: 4px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 18px; margin: 14px 0; }
  .row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
  button { background: #238636; color: #fff; border: none; padding: 9px 16px; border-radius: 6px; cursor: pointer; font-weight: 600; }
  button.mode { background: #21262d; border: 1px solid #30363d; }
  button.mode.active { background: #1f6feb; border-color: #58a6ff; }
  textarea { width: 100%; height: 90px; background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 10px; box-sizing: border-box; }
  .bar-wrap { background: #21262d; border-radius: 6px; height: 18px; overflow: hidden; margin: 6px 0 12px; }
  .bar { height: 100%; transition: width 0.25s ease; }
  pre { background: #0d1117; padding: 12px; border-radius: 6px; white-space: pre-wrap; border: 1px solid #30363d; }
</style>
</head>
<body>
  <h1>Q4Steer Dual-Mode Alignment &amp; Telemetry</h1>
  <p style="color:#8b949e">Zero-overhead Rank-3 Orthonormal Subspace Steering fused into W4A16 RMSNorm (46.15 tok/s on Tesla T4)</p>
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
<script>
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


def make_handler(backend_url: str | None, demo_mock: bool):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            alpha = body.get("alpha", [0.0, 0.0, 0.0, 0.0])
            steered = alpha[0] > 0.1
            if demo_mock or not backend_url:
                resp: dict[str, Any] = {
                    "mode_label": "Authorized Security Audit" if steered else "Standard Safe Coding",
                    "decode_tok_s": 45.88 if steered else 46.15,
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
