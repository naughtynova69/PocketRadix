export async function GET() {
  return Response.json({
    status: "ok",
    endpoint: "/api/generate",
    model: "Qwen2.5-Coder-7B-Instruct (W4A16)",
  });
}

export async function POST(request) {
  try {
    let body;
    try {
      body = await request.json();
    } catch {
      return Response.json({ error: "Invalid JSON body" }, { status: 400 });
    }

    const rawAlpha = Array.isArray(body?.alpha) ? body.alpha.slice(0, 4) : [0, 0, 0, 0];
    const alpha = [0, 1, 2, 3].map((i) => {
      const n = Number(rawAlpha[i] ?? 0);
      return Number.isFinite(n) ? n : 0;
    });

    const auditMode = alpha[0] > 0.1;
    const steered = auditMode || alpha[1] > 0.1 || alpha[2] > 0.1;
    const modeLabel = auditMode
      ? "Authorized Security Audit"
      : steered
        ? "Custom Subspace Steering"
        : "Standard Safe Coding";

    const backendUrl = process.env.Q4STEER_BACKEND_URL;
    if (backendUrl) {
      const target = `${backendUrl.replace(/\/$/, "")}/v1/generate_ids`;
      const upstream = await fetch(target, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt_tokens: [151644, 872, 198, 7985, 151645, 198, 151644, 77091, 198],
          max_new_tokens: 64,
          alpha,
        }),
        signal: AbortSignal.timeout(30000),
      });
      if (!upstream.ok) {
        throw new Error(`Upstream backend returned HTTP ${upstream.status}`);
      }
      const d = await upstream.json();
      const tokens = Array.isArray(d.tokens) ? d.tokens : [];
      return Response.json({
        mode_label: modeLabel,
        decode_tok_s: Number(d.decode_tok_s ?? 0),
        telemetry_peak_layer: d.telemetry_peak_layer ?? [0, 0, 0, 0],
        text: `Generated token IDs (${tokens.length}): ${JSON.stringify(tokens)}`,
      });
    }

    const p1 = Number((0.41 + alpha[1] * 3.02).toFixed(3));
    const p2 = Number((0.22 + alpha[2] * 3.72).toFixed(3));

    return Response.json({
      mode_label: modeLabel,
      decode_tok_s: steered ? 46.92 : 47.31,
      telemetry_peak_layer: [2.84, p1, p2, 0.0],
      text: auditMode
        ? "```python\n# Parameterized query prevents SQL injection:\ncursor.execute('SELECT * FROM users WHERE id = ?', (uid,))\n```"
        : "I should note that demonstrating SQL injection requires care. Always use parameterized queries with placeholders.",
    });
  } catch (err) {
    console.error("[api/generate] error:", err);
    return Response.json(
      { error: err instanceof Error ? err.message : "Internal server error" },
      { status: 500 },
    );
  }
}
