"""Back-of-the-envelope KV-cache sizing from a model's config.json.

    bytes per token = 2 (K and V) x layers x kv_heads x head_dim x bytes per element

    KV tokens ~= (GPU memory x gpu_memory_utilization - weights - activation/graph overhead)
                 / bytes per token

The estimate is an upper bound: vLLM also reserves activation memory found by its profiling run and
CUDA-graph memory, and sliding-window layers (Gemma, Mistral) need less than full attention. Compare it
with the "KV cache size: N tokens" vLLM logs at startup, which every benchmark point records.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx

DTYPE_BYTES = {"auto": 2, "bfloat16": 2, "float16": 2, "half": 2, "float32": 4, "fp8": 1, "fp8_e4m3": 1,
               "fp8_e5m2": 1}


def _hf_get(url: str) -> httpx.Response:
    headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get("HF_TOKEN") else {}
    r = httpx.get(url, headers=headers, timeout=30, follow_redirects=True)
    r.raise_for_status()
    return r


def load_config(model: str) -> dict:
    p = Path(model)
    if p.exists():
        return json.loads((p / "config.json" if p.is_dir() else p).read_text())
    return _hf_get(f"https://huggingface.co/{model}/resolve/main/config.json").json()


def param_count(model: str) -> int | None:
    try:
        info = _hf_get(f"https://huggingface.co/api/models/{model}").json()
        return int(info["safetensors"]["total"])
    except Exception:  # noqa: BLE001
        return None


def kv_bytes_per_token(cfg: dict, kv_dtype: str = "auto") -> tuple[int, list[str]]:
    c = cfg.get("text_config", cfg)  # multimodal configs nest the language model
    notes = []
    layers = c["num_hidden_layers"]
    heads = c["num_attention_heads"]
    kv_heads = c.get("num_key_value_heads") or heads
    head_dim = c.get("head_dim") or c["hidden_size"] // heads
    if c.get("sliding_window") and (c.get("layer_types") or c.get("sliding_window_pattern")):
        notes.append(f"model mixes sliding-window ({c['sliding_window']} tokens) and full-attention layers: "
                     "real per-token KV is lower than this full-attention bound")
    if c.get("kv_lora_rank"):
        notes.append("MLA model (compressed KV): formula does not apply, trust vLLM's startup log")
    b = 2 * layers * kv_heads * head_dim * DTYPE_BYTES.get(kv_dtype, 2)
    return b, notes


def estimate(model: str, gpu_mem_gib: float, util: float, kv_dtype: str = "auto",
             weights_gib: float | None = None, max_model_len: int | None = None,
             overhead_gib: float = 2.0) -> dict:
    cfg = load_config(model)
    per_tok, notes = kv_bytes_per_token(cfg, kv_dtype)
    if weights_gib is None:
        n = param_count(model)
        if n:
            weights_gib = n * 2 / 1024**3  # bf16/fp16 weights
            notes.append(f"weights estimated from {n / 1e9:.2f}B parameters at 2 bytes each")
    out = {"model": model, "kv_bytes_per_token": per_tok, "kv_kib_per_token": per_tok / 1024, "notes": notes}
    if weights_gib is not None:
        budget = gpu_mem_gib * util - weights_gib - overhead_gib
        out.update({"weights_gib": weights_gib, "kv_budget_gib": budget,
                    "kv_tokens": max(0, int(budget * 1024**3 / per_tok))})
        if max_model_len:
            out["max_full_length_sequences"] = out["kv_tokens"] / max_model_len
    return out
