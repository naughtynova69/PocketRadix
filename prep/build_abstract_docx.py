"""
Generates docs/PocketRadix_Abstract_Submission.docx with strict submission formatting:
  - Abstract body word count: strictly 200-250 words
  - Font: Times New Roman
  - Font size: 12 pt (w:sz w:val="24")
  - Line spacing: 1.5 (w:line="360", w:lineRule="auto")
  - 1-inch margins (1440 twips)

Zero external dependencies (pure Python zipfile + xml.etree).
"""

from __future__ import annotations

import os
import zipfile
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

TITLE = "PocketRadix & RetroFlashKV: Unified Tiered-Memory Inference and Decoder-Free Mobile-to-TPU Agent Execution"

ABSTRACT_BODY = (
    "Running frontier agentic and Mixture-of-Experts (MoE) large language models alongside autonomous "
    "phone-use agents on memory-constrained hardware—from 4–6 GB smartphones (Samsung Galaxy F23 5G "
    "with Snapdragon 750G, Apple iPhone 13) and low-VRAM laptops to 16 GiB accelerators (Tesla T4, "
    "Cloud TPU v5e-1)—is severely bottlenecked by memory capacity, key-value (KV) cache growth, and "
    "slow autoregressive decoding. We present PocketRadix and RetroFlashKV, a zero-dependency C++17 "
    "and JAX/Pallas architecture unifying three innovations validated on real pretrained weights on "
    "NVIDIA Tesla T4 GPUs. First, UI-Delta RadixAttention combines vLLM micro-paging (B=8), SGLang "
    "RadixAttention, 3-band stability-sorted Accessibility-DOM serialization, and exact FP32 RoPE "
    "phase re-rotation (max error 4.77e-07), raising real Qwen2.5-3B-Instruct 15-step Android prefix "
    "reuse from 1.53% to 93.78% and cutting measured T4 prefill latency by 4.04x (238.56 ms to "
    "59.02 ms). Second, multiplier-free Fast Walsh-Hadamard asymmetric 4-bit KV quantization "
    "(FWHT-KQV) reduces real Qwen2.5-3B attention KL divergence by 4.48x over symmetric QKQV while "
    "retaining 7/8 Needle-in-a-Haystack passkey accuracy; training-free cross-layer Bellows-KQV "
    "preserves 0.9692–0.8875 cosine fidelity across 4x–13.7x compression, and a closed-form two-layer "
    "lookahead predictor captures 93.46% of Top-20% KV attention mass. On real OLMoE-1B-7B-0125-Instruct "
    "(6.9B MoE, 67,584 held-out routes), power-law hot-expert pinning achieves 66.54% VRAM hits at a "
    "25% budget (0.98 GB W4A16) with 93.11% two-layer Top-16 expert prefetch recall, while analytical "
    "mobile modeling bounds 32K-context 1.5B ternary RSS at 705.4 MB. Third, a 197K-parameter neural "
    "GUI-JEPA policy achieves 100% held-out Top-1 action accuracy in 0.495 ms (GPU) / 0.849 ms (CPU) "
    "with zero decoded tokens, guarded by an anti-injection micro-FSM and bit-exact cryptographic "
    "state unlearning."
)

KEYWORDS = (
    "Keywords: On-Device LLM Inference, Mobile GUI Agents, RadixAttention, PagedAttention, "
    "KV-Cache Compression, Mixture-of-Experts, GUI-JEPA, TPU v5e, Tiered Memory."
)


def _para_xml(text: str, bold: bool = False, align: str = "both", space_after: int = 120) -> str:
    b_tag = "<w:b/><w:bCs/>" if bold else ""
    return (
        f'<w:p>'
        f'<w:pPr>'
        f'<w:spacing w:before="0" w:after="{space_after}" w:line="360" w:lineRule="auto"/>'
        f'<w:jc w:val="{align}"/>'
        f'</w:pPr>'
        f'<w:r>'
        f'<w:rPr>'
        f'<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
        f'{b_tag}'
        f'<w:sz w:val="24"/><w:szCs w:val="24"/>'
        f'</w:rPr>'
        f'<w:t xml:space="preserve">{escape(text)}</w:t>'
        f'</w:r>'
        f'</w:p>'
    )


def build_docx(out_path: str) -> None:
    body_words = len(ABSTRACT_BODY.split())
    assert 200 <= body_words <= 250, f"Abstract body word count {body_words} outside [200, 250]!"

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:body>'
        + _para_xml(TITLE, bold=True, align="center", space_after=160)
        + _para_xml("Abstract", bold=True, align="center", space_after=120)
        + _para_xml(ABSTRACT_BODY, bold=False, align="both", space_after=160)
        + _para_xml(KEYWORDS, bold=False, align="left", space_after=0)
        + '<w:sectPr>'
        + '<w:pgSz w:w="12240" w:h="15840"/>'
        + '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/>'
        + '</w:sectPr>'
        + '</w:body></w:document>'
    )

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '</Types>'
    )

    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        '</Relationships>'
    )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", document_xml)

    # Automated OOXML verification
    with zipfile.ZipFile(out_path, "r") as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    fonts = {el.attrib.get(f"{{{ns['w']}}}ascii") for el in root.findall(".//w:rFonts", ns)}
    sizes = {el.attrib.get(f"{{{ns['w']}}}val") for el in root.findall(".//w:sz", ns)}
    lines = {el.attrib.get(f"{{{ns['w']}}}line") for el in root.findall(".//w:spacing", ns)}
    assert fonts == {"Times New Roman"}, f"Unexpected fonts: {fonts}"
    assert sizes == {"24"}, f"Unexpected font sizes: {sizes}"
    assert lines == {"360"}, f"Unexpected line spacing: {lines}"
    print(f"[PASS] Built & verified {out_path} | body_words={body_words} (limit 200-250) | Times New Roman 12pt | 1.5 spacing")


if __name__ == "__main__":
    build_docx("docs/PocketRadix_Abstract_Submission.docx")
