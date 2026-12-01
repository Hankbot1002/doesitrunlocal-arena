#!/usr/bin/env python3
"""Standalone local hardware benchmark harness for OpenAI-compatible inference servers.

Measures cold/warm prefill tok/s and 1-stream / 4-stream decode tok/s against
any OpenAI-compatible local endpoint and emits a `dirl.hardware-receipt.v1` JSON receipt.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any
import urllib.error
import urllib.request


RECEIPT_SCHEMA = "dirl.hardware-receipt.v1"

_SEED_PARAGRAPH = (
    "In multi-agent strategy benchmarks, each decision requires tracking resource "
    "balances, positional leverage, opponent win clocks, and legal move constraints "
    "without relying on external tools or hidden state. "
)


def _build_prompt(target_tokens: int, salt: str) -> str:
    """Construct a deterministic prompt scaled to approximately `target_tokens`."""
    # Rough 4 chars/token approximation keeps the harness stdlib-only.
    target_chars = max(128, target_tokens * 4)
    header = f"Benchmark run {salt}. Summarize the strategic principle below in one sentence.\n\n"
    repeats = max(1, (target_chars - len(header)) // len(_SEED_PARAGRAPH) + 1)
    body = (_SEED_PARAGRAPH * repeats)[: max(64, target_chars - len(header))]
    return header + body


def _detect_model(base_url: str, api_key: str, timeout: float) -> str:
    """Query GET /models to auto-select the first served model ID."""
    url = f"{base_url.rstrip('/')}/models"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    data = payload.get("data") or []
    if not data or not isinstance(data, list):
        raise RuntimeError(f"No models returned from {url}; pass --model explicitly.")
    model_id = str(data[0].get("id") or "").strip()
    if not model_id:
        raise RuntimeError(f"Invalid /models entry from {url}; pass --model explicitly.")
    return model_id


def _stream_completion(
    base_url: str,
    model: str,
    api_key: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    """Send a single streaming chat completion request and return measured timings."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t_start = time.perf_counter()
    t_first: float | None = None
    chunks_text: list[str] = []
    usage: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if isinstance(evt.get("usage"), dict):
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if piece is None:
                    piece = delta.get("reasoning_content")
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks_text.append(str(piece))

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end

    text = "".join(chunks_text)
    total_s = max(1e-6, t_end - t_start)
    ttft_s = max(1e-6, t_first - t_start)
    decode_s = max(1e-6, t_end - t_first)

    prompt_tokens = int(usage.get("prompt_tokens") or max(1, len(prompt) // 4))
    completion_tokens = int(usage.get("completion_tokens") or max(1, len(text) // 4))

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "decode_ms": round(decode_s * 1000.0, 2),
        "total_ms": round(total_s * 1000.0, 2),
        "prefill_tok_s": round(prompt_tokens / ttft_s, 2),
        "decode_tok_s": round(completion_tokens / decode_s, 2),
    }


def run_benchmark(
    *,
    base_url: str,
    model: str | None = None,
    api_key: str = "EMPTY",
    prompt_tokens: int = 1024,
    max_tokens: int = 128,
    streams: int = 4,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Run cold/warm prefill and 1-stream/N-stream decode benchmarks."""
    resolved_model = model or _detect_model(base_url, api_key, timeout)
    stream_count = max(1, int(streams))

    # 1. Cold prefill (unique prompt salt avoids prefix-cache hit)
    cold_prompt = _build_prompt(prompt_tokens, salt=f"cold-{int(time.time())}")
    cold = _stream_completion(
        base_url=base_url,
        model=resolved_model,
        api_key=api_key,
        prompt=cold_prompt,
        max_tokens=min(32, max_tokens),
        timeout=timeout,
    )

    # 2. Warm prefill (repeated identical prompt immediately following)
    warm_prompt = _build_prompt(prompt_tokens, salt="warm-steady")
    _ = _stream_completion(
        base_url=base_url,
        model=resolved_model,
        api_key=api_key,
        prompt=warm_prompt,
        max_tokens=16,
        timeout=timeout,
    )
    warm = _stream_completion(
        base_url=base_url,
        model=resolved_model,
        api_key=api_key,
        prompt=warm_prompt,
        max_tokens=min(32, max_tokens),
        timeout=timeout,
    )

    # 3. 1-stream decode
    decode_prompt = _build_prompt(min(256, prompt_tokens), salt="decode-1")
    single = _stream_completion(
        base_url=base_url,
        model=resolved_model,
        api_key=api_key,
        prompt=decode_prompt,
        max_tokens=max_tokens,
        timeout=timeout,
    )

    # 4. N-stream concurrent decode (default 4-stream)
    t_batch0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=stream_count) as pool:
        futs = [
            pool.submit(
                _stream_completion,
                base_url=base_url,
                model=resolved_model,
                api_key=api_key,
                prompt=_build_prompt(min(256, prompt_tokens), salt=f"decode-batch-{i}"),
                max_tokens=max_tokens,
                timeout=timeout,
            )
            for i in range(stream_count)
        ]
        batch_runs = [f.result() for f in futs]
    batch_wall_s = max(1e-6, time.perf_counter() - t_batch0)
    batch_tokens = sum(r["completion_tokens"] for r in batch_runs)
    batch_agg_tok_s = round(batch_tokens / batch_wall_s, 2)
    batch_per_stream_tok_s = round(
        sum(r["decode_tok_s"] for r in batch_runs) / len(batch_runs), 2
    )

    return {
        "schema": RECEIPT_SCHEMA,
        "measured_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "os": platform.system(),
            "arch": platform.machine(),
            "cpu_cores": os.cpu_count(),
            "python": platform.python_version(),
        },
        "target": {
            "base_url": base_url,
            "model": resolved_model,
            "target_prompt_tokens": prompt_tokens,
            "max_tokens": max_tokens,
            "concurrent_streams": stream_count,
        },
        "metrics": {
            "cold_prefill_tok_s": cold["prefill_tok_s"],
            "warm_prefill_tok_s": warm["prefill_tok_s"],
            "decode_1_stream_tok_s": single["decode_tok_s"],
            "decode_4_stream_agg_tok_s": batch_agg_tok_s if stream_count == 4 else None,
            "decode_n_stream_agg_tok_s": batch_agg_tok_s,
            "decode_n_stream_per_stream_tok_s": batch_per_stream_tok_s,
        },
        "runs": {
            "cold_prefill": cold,
            "warm_prefill": warm,
            "decode_1_stream": single,
            "decode_n_stream": {
                "streams": stream_count,
                "wall_ms": round(batch_wall_s * 1000.0, 2),
                "total_completion_tokens": batch_tokens,
                "aggregate_tok_s": batch_agg_tok_s,
                "per_stream_mean_tok_s": batch_per_stream_tok_s,
                "samples": batch_runs,
            },
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure cold/warm prefill and 1/4-stream decode tok/s on an OpenAI-compatible local server."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000/v1",
        help="OpenAI-compatible /v1 base URL (default: http://127.0.0.1:8000/v1).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model ID to pass in /chat/completions (auto-detected from /models if omitted).",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        help="Optional Bearer API key (defaults to $OPENAI_API_KEY or EMPTY).",
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=1024,
        help="Approximate prompt length in tokens for prefill runs (default: 1024).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Max completion tokens for decode runs (default: 128).",
    )
    parser.add_argument(
        "--streams",
        type=int,
        default=4,
        help="Concurrent stream count for multi-stream decode (default: 4).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-request HTTP timeout in seconds (default: 120.0).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("./bench-receipt.json"),
        help="Output path for the dirl.hardware-receipt.v1 JSON receipt.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        receipt = run_benchmark(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            prompt_tokens=args.prompt_tokens,
            max_tokens=args.max_tokens,
            streams=args.streams,
            timeout=args.timeout,
        )
    except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
        print(f"ERROR: benchmark failed against {args.base_url}: {exc}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    m = receipt["metrics"]
    print(
        f"[dirl.hardware-receipt.v1] model={receipt['target']['model']} | "
        f"cold_prefill={m['cold_prefill_tok_s']} tok/s | "
        f"warm_prefill={m['warm_prefill_tok_s']} tok/s | "
        f"1_stream={m['decode_1_stream_tok_s']} tok/s | "
        f"{receipt['target']['concurrent_streams']}_stream_agg={m['decode_n_stream_agg_tok_s']} tok/s | "
        f"receipt={args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
