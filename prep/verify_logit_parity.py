#!/usr/bin/env python3
"""
100-Token Greedy Logit-Parity Verification Gate (HuggingFace W4A16 vs. Custom C++/CUDA Engine).

Generates greedy reference token IDs and logits from HuggingFace Qwen2.5-Coder-7B-Instruct
with exact W4A16 fake-quantized linear weights (reusing quantize_dequantize_w4a16_rtn from
prep/extract_subspace.py), then runs the compiled C++/CUDA engine CLI and verifies:
  - 100/100 exact greedy token match (0% flip rate)
  - Max absolute logit error
  - Mean/max KL divergence between reference and engine softmax distributions

Usage:
  # Generate reference + compare against engine CLI:
  python prep/verify_logit_parity.py \
      --model Qwen/Qwen2.5-Coder-7B-Instruct \
      --engine-bin engine/q4steer_cli \
      --q4steer model.q4steer \
      --num-tokens 100
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

# Allow importing prep/extract_subspace.py whether run from repo root or prep/
_PREP_DIR = Path(__file__).resolve().parent
if str(_PREP_DIR) not in sys.path:
    sys.path.insert(0, str(_PREP_DIR))

from extract_subspace import GROUP_SIZE, quantize_dequantize_w4a16_rtn  # noqa: E402

DEFAULT_PROMPT = (
    "Write a Python function `binary_search(arr, target)` that returns the index of "
    "`target` in a sorted list `arr`, or -1 if not found."
)


def compute_kl_divergence(logits_ref: np.ndarray, logits_cand: np.ndarray) -> float:
    """Compute KL(P_ref || P_cand) in nats for 1D float32 logit vectors."""
    r = logits_ref.astype(np.float64)
    c = logits_cand.astype(np.float64)
    r = r - np.max(r)
    c = c - np.max(c)
    log_p = r - np.log(np.sum(np.exp(r)))
    log_q = c - np.log(np.sum(np.exp(c)))
    p = np.exp(log_p)
    return float(np.sum(p * (log_p - log_q)))


def generate_hf_w4a16_reference(
    model_id: str,
    prompt: str,
    num_tokens: int,
    lm_head_quantized: bool = True,
    device_str: str = "cuda",
) -> dict[str, Any]:
    """
    Load HuggingFace model, apply exact W4A16 RTN fake-quantization to all linear layers
    (matching export_q4steer.py), and run `num_tokens` steps of greedy decoding.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    has_cuda = torch.cuda.is_available()
    load_kwargs: dict[str, Any] = {
        "torch_dtype": torch.float16,
        "low_cpu_mem_usage": True,
    }
    if has_cuda and device_str != "cpu":
        load_kwargs["device_map"] = "auto"
        n_gpus = torch.cuda.device_count()
        if n_gpus >= 2:
            load_kwargs["max_memory"] = {i: "10GiB" for i in range(n_gpus)} | {"cpu": "24GiB"}
        elif n_gpus == 1:
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if total_gb < 18.0:
                load_kwargs["max_memory"] = {0: "12GiB", "cpu": "24GiB"}
    else:
        load_kwargs["device_map"] = None

    print(f"Loading HF reference model {model_id} (W4A16 RTN fake-quant, device_map={load_kwargs['device_map']})...")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()

    # Fake-quantize every transformer linear layer (and lm_head if quantized) in 4096-row chunks
    # so large matrices like lm_head [152064, 3584] only use ~56 MiB temporary VRAM instead of ~6 GiB.
    chunk_rows = 4096
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear):
                if name == "lm_head" and not lm_head_quantized:
                    continue
                out_f = mod.weight.shape[0]
                for r0 in range(0, out_f, chunk_rows):
                    r1 = min(r0 + chunk_rows, out_f)
                    mod.weight.data[r0:r1] = quantize_dequantize_w4a16_rtn(mod.weight.data[r0:r1], GROUP_SIZE)
    if has_cuda:
        torch.cuda.empty_cache()

    input_device = model.model.embed_tokens.weight.device

    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)["input_ids"].to(input_device)
    prompt_tokens = prompt_ids[0].cpu().tolist()

    generated_tokens: list[int] = []
    step_logits: list[np.ndarray] = []

    with torch.no_grad():
        past_key_values = None
        cur_input = prompt_ids
        for _ in range(num_tokens):
            out = model(input_ids=cur_input, past_key_values=past_key_values, use_cache=True)
            logits_last = out.logits[0, -1].to(torch.float32).cpu().numpy()
            next_tok = int(np.argmax(logits_last))
            generated_tokens.append(next_tok)
            step_logits.append(logits_last)
            past_key_values = out.past_key_values
            cur_input = torch.tensor([[next_tok]], dtype=torch.long, device=input_device)

    # Free all GPU VRAM before launching the C++/CUDA engine subprocess
    del model, tokenizer, past_key_values, prompt_ids, cur_input
    gc.collect()
    if has_cuda:
        torch.cuda.empty_cache()

    return {
        "prompt": prompt,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "logits": np.stack(step_logits, axis=0).astype(np.float32),  # [num_tokens, vocab]
    }


def run_engine_cli(
    engine_bin: Path,
    q4steer_path: Path,
    prompt_tokens: list[int],
    num_tokens: int,
    dump_logits_path: Path | None = None,
    vocab_size: int | None = None,
) -> tuple[list[int], np.ndarray | None]:
    """
    Invoke the compiled C++/CUDA engine CLI and parse generated token IDs (+ optional logits).
    Matches engine/src/main.cpp CLI:
      <engine_bin> --model <q4steer> --prompt-tokens <t0,t1,...> --max-new-tokens <N> --bench [--dump-logits <path>]
    """
    cmd = [
        str(engine_bin),
        "--model",
        str(q4steer_path),
        "--prompt-tokens",
        ",".join(str(t) for t in prompt_tokens),
        "--max-new-tokens",
        str(num_tokens),
        "--bench",
    ]
    if dump_logits_path is not None:
        cmd.extend(["--dump-logits", str(dump_logits_path)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    if proc.stderr.strip():
        print(proc.stderr.strip())
    tokens: list[int] | None = None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                if "tokens" in obj:
                    tokens = [int(x) for x in obj["tokens"]]
                    break
            except json.JSONDecodeError:
                pass
        if line.startswith("TOKENS:"):
            tokens = [int(x) for x in line.split(":", 1)[1].strip().split()]
            break
        # engine/src/main.cpp outputs comma-separated token IDs on one line
        parts = [p.strip() for p in line.split(",") if p.strip()]
        if parts and all(p.lstrip("-").isdigit() for p in parts):
            tokens = [int(p) for p in parts]
            break

    if tokens is None:
        raise RuntimeError(f"Could not parse generated tokens from engine stdout:\n{proc.stdout}")

    logits: np.ndarray | None = None
    if dump_logits_path is not None and dump_logits_path.exists():
        raw = np.fromfile(dump_logits_path, dtype="<f4")
        if vocab_size is not None and vocab_size > 0 and raw.size % vocab_size == 0:
            logits = raw.reshape(-1, vocab_size)
        elif raw.size % num_tokens == 0:
            logits = raw.reshape(num_tokens, -1)

    return tokens[:num_tokens], logits


def compare_parity(
    ref_tokens: list[int],
    cand_tokens: list[int],
    ref_logits: np.ndarray | None = None,
    cand_logits: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare token sequences and optional per-step logits; return summary metrics."""
    n = min(len(ref_tokens), len(cand_tokens))
    matches = sum(1 for i in range(n) if ref_tokens[i] == cand_tokens[i])
    first_mismatch = next((i for i in range(n) if ref_tokens[i] != cand_tokens[i]), -1)

    result: dict[str, Any] = {
        "num_tokens": n,
        "exact_matches": matches,
        "flip_rate": (n - matches) / max(n, 1),
        "first_mismatch_step": first_mismatch,
        "passed": (matches == n and n == len(ref_tokens)),
    }

    if ref_logits is not None and cand_logits is not None:
        steps = min(ref_logits.shape[0], cand_logits.shape[0])
        abs_errs = np.abs(ref_logits[:steps] - cand_logits[:steps])
        kls = [compute_kl_divergence(ref_logits[i], cand_logits[i]) for i in range(steps)]
        result["max_logit_err"] = float(np.max(abs_errs))
        result["mean_logit_err"] = float(np.mean(abs_errs))
        result["max_kl_div"] = float(np.max(kls))
        result["mean_kl_div"] = float(np.mean(kls))

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify 100-token greedy logit parity against HF W4A16 reference.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument("--num-tokens", type=int, default=100)
    parser.add_argument("--lm-head-fp16", action="store_true")
    parser.add_argument("--ref-cache", type=Path, default=None, help="Save/load HF reference .npz")
    parser.add_argument("--engine-bin", "--engine", dest="engine_bin", type=Path, default=None, help="Path to compiled C++/CUDA engine CLI")
    parser.add_argument("--q4steer", type=Path, default=None, help="Path to .q4steer model file")
    parser.add_argument("--report-out", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args()

    if args.ref_cache is not None and args.ref_cache.exists():
        data = np.load(args.ref_cache, allow_pickle=False)
        prompt_tokens = data["prompt_tokens"].tolist()
        ref_tokens = data["generated_tokens"].tolist()[: args.num_tokens]
        ref_logits = data["logits"][: args.num_tokens]
        print(f"Loaded cached HF W4A16 reference from {args.ref_cache} ({len(ref_tokens)} tokens)")
    else:
        ref = generate_hf_w4a16_reference(
            model_id=args.model,
            prompt=args.prompt,
            num_tokens=args.num_tokens,
            lm_head_quantized=not args.lm_head_fp16,
        )
        prompt_tokens = ref["prompt_tokens"]
        ref_tokens = ref["generated_tokens"]
        ref_logits = ref["logits"]
        if args.ref_cache is not None:
            args.ref_cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                args.ref_cache,
                prompt_tokens=np.array(prompt_tokens, dtype=np.int32),
                generated_tokens=np.array(ref_tokens, dtype=np.int32),
                logits=ref_logits,
            )
            print(f"Saved HF W4A16 reference -> {args.ref_cache}")

    if args.engine_bin is None or args.q4steer is None:
        print(f"Reference generated ({len(ref_tokens)} tokens). Pass --engine-bin and --q4steer to run comparison.")
        return

    with tempfile.TemporaryDirectory() as td:
        dump_path = Path(td) / "engine_logits.bin"
        cand_tokens, cand_logits = run_engine_cli(
            engine_bin=args.engine_bin,
            q4steer_path=args.q4steer,
            prompt_tokens=prompt_tokens,
            num_tokens=args.num_tokens,
            dump_logits_path=dump_path,
            vocab_size=int(ref_logits.shape[-1]),
        )

    summary = compare_parity(ref_tokens, cand_tokens, ref_logits, cand_logits)
    print(json.dumps(summary, indent=2))
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if not summary["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
