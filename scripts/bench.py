#!/usr/bin/env python3
"""Reproducible hot-path benchmark suite for voice-dictation (Before vs After)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from voice_dictation.config import apply_corrections
from voice_dictation.context import (
    extract_proper_nouns_from_text,
    harvest_workspace_terms,
    sanitize_title,
)
from voice_dictation.learner import read_history
from voice_dictation.transcriber import (
    _decode_riva_recognize_response,
    _encode_riva_recognize_request,
)


def _median_ms(fn, runs: int = 7) -> float:
    fn()  # warmup
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def bench_apply_corrections() -> float:
    rules = {f"misheardterm{i}": f"ProperTerm{i}" for i in range(200)}
    rules["kapersky"] = "Katsyaa"
    rules["gateway teleran"] = "Gateway Telegram"
    paragraph = (
        "Cek Kapersky di gateway teleran sekarang dengan misheardterm42 dan misheardterm199 "
        "serta beberapa kalimat biasa tanpa kecocokan di sini. "
    ) * 40  # ~5.5 KB transcript
    return _median_ms(lambda: apply_corrections(paragraph, rules), runs=9)


def bench_read_history_tail() -> float:
    with tempfile.TemporaryDirectory() as tmp:
        state_dir = Path(tmp)
        line = json.dumps({"timestamp_utc": "2026-12-15T00:00:00Z", "provider": "gemini", "text": "Cek repo NeuralKats hari ini."}) + "\n"
        (state_dir / "history.jsonl").write_text(line * 40000, encoding="utf-8")
        return _median_ms(lambda: read_history(state_dir=state_dir, limit=20), runs=7)


def bench_riva_protobuf() -> float:
    pcm = bytes(range(256)) * 640  # 163 KB (~5s of 16kHz mono PCM)

    def _ld(num: int, payload: bytes) -> bytes:
        n = len(payload)
        out = bytearray([(num << 3) | 2])
        while True:
            b = n & 0x7F
            n >>= 7
            out.append(b | 0x80 if n else b)
            if not n:
                break
        return bytes(out) + payload

    chunk = _ld(1, _ld(1, _ld(1, b"Halo bro cek repo NeuralKats sekarang juga")))
    resp = chunk * 100

    def run():
        _encode_riva_recognize_request(pcm, sample_rate=16000, channels=1, language="id")
        _decode_riva_recognize_response(resp)

    return _median_ms(run, runs=9)


def bench_context_harvester() -> float:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i in range(250):
            (root / f"project-alpha-{i}-neuralkats").mkdir()
        text = ("Lagi ngerjain Katsyaa di HyperFrames bersama NeuralKats dan DespillEngine. " * 200)

        def run():
            harvest_workspace_terms([root], max_entries_per_root=20)
            extract_proper_nouns_from_text(text, min_count=2)
            sanitize_title("API sk-1234567890abcdef12345678 https://example.com/a?token=xyz " * 20)

        return _median_ms(run, runs=7)


def bench_cli_cold_start() -> float:
    py = sys.executable

    def run():
        subprocess.run(
            [py, "-c", "import voice_dictation.cli as c; c.build_parser()"],
            capture_output=True,
            check=True,
        )

    return _median_ms(run, runs=7)


def main() -> None:
    results = {
        "apply_corrections_200rules_5kb_ms": round(bench_apply_corrections(), 3),
        "read_history_tail20_from_40k_ms": round(bench_read_history_tail(), 3),
        "riva_protobuf_163kb_roundtrip_ms": round(bench_riva_protobuf(), 3),
        "context_harvest_250dirs_text_ms": round(bench_context_harvester(), 3),
        "cli_cold_start_import_ms": round(bench_cli_cold_start(), 3),
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
