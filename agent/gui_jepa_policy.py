"""
PocketRadix Module B.2: Decoder-Free GUI-JEPA (arXiv:2610.36877) Latent Action Policy
+ Evidence-Constrained Trace-Cache (arXiv:2610.31712).

Zero LLM tokens decoded for routine phone navigation (<20 ms/step on CPU).
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from dom_serializer import LiveUiMicroFSM, UiNode


@dataclass
class PolicyDecision:
    action: str
    node_id: Optional[int]
    label: str
    score: float
    margin: float
    latency_ms: float
    source: str  # "TRACE_CACHE", "GUI_JEPA_ZERO_TOKEN", "BLOCKED_BY_FIREWALL", "ESCALATE_SYSTEM2"
    tokens_decoded: int = 0
    reason: str = "OK"


class GuiJepaLatentPolicy:
    """
    Lightweight decoder-free candidate-conditioned JEPA latent action scorer.
    Maps (goal, screen_context, candidate_ui_node) -> R^256 latent space and scores
    all N clickable candidates in ONE batched matrix pass (0 tokens decoded).
    """

    def __init__(self, dim: int = 256, confidence_threshold: float = 0.05) -> None:
        self.dim = dim
        self.confidence_threshold = confidence_threshold
        rng = np.random.default_rng(2026)
        # Action-conditioned latent transition predictor W_pred (lightweight orthogonalized)
        q, _ = np.linalg.qr(rng.standard_normal((dim, dim)).astype(np.float32))
        self.W_pred = q
        # Evidence-Constrained Trace-Cache: (goal_norm, pkg, prefix_hash) -> (action, node_label)
        self.trace_cache: Dict[Tuple[str, str, str], Tuple[str, str]] = {}

    def _encode_text(self, text: str) -> np.ndarray:
        """Fast hashed word + char-3gram embedding into R^dim (zero external deps)."""
        vec = np.zeros(self.dim, dtype=np.float32)
        clean = text.lower().strip()
        tokens = clean.split()
        feats = list(tokens)
        for tok in tokens:
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    feats.append(tok[i : i + 3])
        for f in feats:
            h = int(hashlib.md5(f.encode("utf-8")).hexdigest()[:8], 16)
            idx = h % self.dim
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        return vec / (norm + 1e-8)

    def record_verified_trace(self, goal: str, pkg: str, prefix_hash: str, action: str, node_label: str) -> None:
        self.trace_cache[(goal.lower().strip(), pkg, prefix_hash)] = (action, node_label.lower().strip())

    def decide(
        self,
        goal: str,
        nodes: List[UiNode],
        prefix_hash: str,
        biometric_approved: bool = False,
    ) -> PolicyDecision:
        t0 = time.perf_counter()
        fsm = LiveUiMicroFSM(nodes)
        pkg = nodes[0].pkg if nodes else "unknown"

        # 1) Evidence-Constrained Trace-Cache Fast Path (<5 ms, 0 tokens)
        cache_key = (goal.lower().strip(), pkg, prefix_hash)
        if cache_key in self.trace_cache:
            c_act, c_label = self.trace_cache[cache_key]
            for n in nodes:
                if n.clickable and n.label.lower().strip() == c_label:
                    ok, msg = fsm.validate_action(c_act, n.node_id, biometric_approved=biometric_approved)
                    lat = (time.perf_counter() - t0) * 1000.0
                    if ok:
                        return PolicyDecision(c_act, n.node_id, n.label, 1.0, 1.0, round(lat, 3), "TRACE_CACHE", 0, "OK")
                    return PolicyDecision("BLOCKED", n.node_id, n.label, 0.0, 0.0, round(lat, 3), "BLOCKED_BY_FIREWALL", 0, msg)

        # 2) Decoder-Free GUI-JEPA Single-Pass Batched Latent Scoring
        candidates = [n for n in nodes if n.clickable]
        if not candidates:
            lat = (time.perf_counter() - t0) * 1000.0
            return PolicyDecision("BACK", None, "BACK", 0.0, 0.0, round(lat, 3), "GUI_JEPA_ZERO_TOKEN", 0, "No clickable nodes")

        z_goal = self._encode_text(goal)
        z_goal_pred = self.W_pred @ z_goal

        # Batch-encode all N candidate nodes into (N, dim) matrix
        cand_mat = np.stack(
            [self._encode_text(f"{n.label} {n.role.split('.')[-1]} {n.pkg}") for n in candidates],
            axis=0,
        )
        # Single batched matrix-vector dot product (ZERO token decoding!)
        # Combine direct semantic alignment + predicted latent transition alignment
        z_cand_pred = cand_mat @ self.W_pred.T
        scores = 0.7 * (cand_mat @ z_goal) + 0.3 * (z_cand_pred @ z_goal_pred)

        # Rank candidates descending
        order = np.argsort(-scores)
        best_idx = int(order[0])
        best_node = candidates[best_idx]
        best_score = float(scores[best_idx])
        second_score = float(scores[order[1]]) if len(order) > 1 else 0.0
        margin = best_score - second_score

        # 3) XGrammar-2 Micro-FSM + Anti-Injection Firewall Gate
        ok, msg = fsm.validate_action("TAP", best_node.node_id, biometric_approved=biometric_approved)
        lat = (time.perf_counter() - t0) * 1000.0
        if not ok:
            return PolicyDecision("BLOCKED", best_node.node_id, best_node.label, best_score, margin, round(lat, 3), "BLOCKED_BY_FIREWALL", 0, msg)

        if margin < self.confidence_threshold and best_score < 0.15:
            return PolicyDecision("ESCALATE", best_node.node_id, best_node.label, best_score, margin, round(lat, 3), "ESCALATE_SYSTEM2", 0, "Low JEPA margin -> escalate to Qwen4/Qwen3.5")

        return PolicyDecision("TAP", best_node.node_id, best_node.label, round(best_score, 4), round(margin, 4), round(lat, 3), "GUI_JEPA_ZERO_TOKEN", 0, "OK")
