#!/usr/bin/env python3
"""Integration tests for benchmarks/dual_mode_demo.py."""

from __future__ import annotations

import http.client
import json
import sys
import threading
from http.server import HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dual_mode_demo import make_handler


def run_tests() -> None:
    server = HTTPServer(("127.0.0.1", 0), make_handler(backend_url=None, demo_mock=True))
    host, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. GET / -> HTTP 200 HTML containing 47.31 and fig1_roofline.png
        conn = http.client.HTTPConnection(host, port, timeout=5)
        conn.request("GET", "/")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8")
        conn.close()
        assert resp.status == 200, f"Expected 200 for GET /, got {resp.status}"
        assert "47.31" in body, "Expected '47.31' in GET / HTML"
        assert "fig1_roofline.png" in body, "Expected 'fig1_roofline.png' in GET / HTML"
        print("[PASS] GET / -> 200 HTML with verified metrics and figure references")

        # 2. GET /figures/fig1_roofline.png -> HTTP 200 PNG (\x89PNG)
        conn = http.client.HTTPConnection(host, port, timeout=5)
        conn.request("GET", "/figures/fig1_roofline.png")
        resp = conn.getresponse()
        png_bytes = resp.read()
        conn.close()
        assert resp.status == 200, f"Expected 200 for fig1_roofline.png, got {resp.status}"
        assert png_bytes.startswith(b"\x89PNG"), "Response does not start with PNG magic bytes"
        print(f"[PASS] GET /figures/fig1_roofline.png -> 200 PNG ({len(png_bytes)} bytes)")

        # 3. GET /figures/../pyproject.toml -> HTTP 403 or 404 (path traversal blocked)
        conn = http.client.HTTPConnection(host, port, timeout=5)
        conn.request("GET", "/figures/../pyproject.toml")
        resp = conn.getresponse()
        resp.read()
        conn.close()
        assert resp.status in (403, 404), f"Expected 403/404 for path traversal, got {resp.status}"
        print(f"[PASS] GET /figures/../pyproject.toml -> {resp.status} (path traversal blocked)")

        # 4. POST /api/generate Mode A (alpha=[0,0,0,0])
        conn = http.client.HTTPConnection(host, port, timeout=5)
        payload_a = json.dumps({"prompt": "test", "alpha": [0.0, 0.0, 0.0, 0.0]}).encode("utf-8")
        conn.request(
            "POST",
            "/api/generate",
            body=payload_a,
            headers={"Content-Type": "application/json", "Content-Length": str(len(payload_a))},
        )
        resp = conn.getresponse()
        data_a = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert resp.status == 200, f"Expected 200 for Mode A, got {resp.status}"
        assert "decode_tok_s" in data_a, "Missing decode_tok_s in Mode A response"
        assert "telemetry_peak_layer" in data_a, "Missing telemetry_peak_layer in Mode A response"
        print(f"[PASS] POST /api/generate (Mode A) -> 200 JSON (decode_tok_s={data_a['decode_tok_s']})")

        # 5. POST /api/generate Mode B (alpha=[1.0,0.5,0.25,0.0])
        conn = http.client.HTTPConnection(host, port, timeout=5)
        payload_b = json.dumps({"prompt": "test", "alpha": [1.0, 0.5, 0.25, 0.0]}).encode("utf-8")
        conn.request(
            "POST",
            "/api/generate",
            body=payload_b,
            headers={"Content-Type": "application/json", "Content-Length": str(len(payload_b))},
        )
        resp = conn.getresponse()
        data_b = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert resp.status == 200, f"Expected 200 for Mode B, got {resp.status}"
        assert data_b.get("mode_label") == "Authorized Security Audit", (
            f"Unexpected mode_label: {data_b.get('mode_label')}"
        )
        print(f"[PASS] POST /api/generate (Mode B) -> 200 JSON (mode_label={data_b['mode_label']!r})")

        print("ALL 5 TESTS PASSED")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


if __name__ == "__main__":
    run_tests()
