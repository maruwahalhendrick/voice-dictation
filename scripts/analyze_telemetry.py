#!/usr/bin/env python3
"""Reproducible longitudinal telemetry analyzer for voice-dictation history.jsonl.

Outputs verified empirical metrics (latency percentiles, RTF, provider breakdown,
cleanup vs deterministic overhead, before/after fail-fast timeout comparison)
suitable for Research Notes, Technical Notes, and academic papers.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_HISTORY_PATH = Path.home() / ".local/state/voice-dictation/history.jsonl"
FAIL_FAST_CUTOFF_IDX = 248  # 0-based index of #249 (first entry after commit 1bf1ca4)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return ordered[int(k)]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def summarize_slice(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"count": 0}
    lats = [float(r["elapsed_sec"]) for r in rows if isinstance(r.get("elapsed_sec"), (int, float))]
    durs = [float(r["audio_duration_sec"]) for r in rows if isinstance(r.get("audio_duration_sec"), (int, float)) and r["audio_duration_sec"] > 0]
    rtfs = [
        float(r["elapsed_sec"]) / float(r["audio_duration_sec"])
        for r in rows
        if isinstance(r.get("elapsed_sec"), (int, float))
        and isinstance(r.get("audio_duration_sec"), (int, float))
        and r["audio_duration_sec"] > 0
    ]
    cleanup_rows = [r for r in rows if r.get("cleanup_used")]
    cleanup_secs = [float(r["cleanup_sec"]) for r in cleanup_rows if isinstance(r.get("cleanup_sec"), (int, float))]
    raw_changed = sum(1 for r in rows if r.get("raw_text") and r.get("raw_text") != r.get("text"))
    fallbacks = sum(1 for r in rows if r.get("fallback_reason"))
    providers = Counter(f"{r.get('provider', '?')}/{r.get('model', '?')}" for r in rows)
    words = [len(str(r.get("text", "")).split()) for r in rows]

    return {
        "count": n,
        "total_audio_min": round(sum(durs) / 60.0, 2) if durs else 0.0,
        "median_audio_sec": round(statistics.median(durs), 2) if durs else 0.0,
        "median_words": round(statistics.median(words), 1) if words else 0.0,
        "latency_p50_sec": round(percentile(lats, 50), 3),
        "latency_p90_sec": round(percentile(lats, 90), 3),
        "latency_p95_sec": round(percentile(lats, 95), 3),
        "latency_p99_sec": round(percentile(lats, 99), 3),
        "latency_max_sec": round(max(lats), 3) if lats else 0.0,
        "rtf_p50": round(percentile(rtfs, 50), 3) if rtfs else 0.0,
        "rtf_p95": round(percentile(rtfs, 95), 3) if rtfs else 0.0,
        "postproc_modified_count": raw_changed,
        "postproc_modified_pct": round(100.0 * raw_changed / n, 1),
        "fallback_count": fallbacks,
        "cleanup_used_count": len(cleanup_rows),
        "cleanup_median_sec": round(statistics.median(cleanup_secs), 3) if cleanup_secs else None,
        "cleanup_max_sec": round(max(cleanup_secs), 3) if cleanup_secs else None,
        "providers": dict(providers.most_common()),
    }


def load_history(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except Exception:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def format_markdown(report: dict[str, Any]) -> str:
    ov = report["overall"]
    pre = report["pre_fail_fast"]
    post = report["post_fail_fast"]
    lines = [
        "### Longitudinal Telemetry Summary",
        "",
        "| Cohort | N | Audio (min) | P50 Lat (s) | P95 Lat (s) | P99 Lat (s) | Max Lat (s) | Median RTF | Fallbacks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| All sessions (`#1–#{ov['count']}`) | {ov['count']} | {ov['total_audio_min']:.2f} | {ov['latency_p50_sec']:.2f} | {ov['latency_p95_sec']:.2f} | {ov['latency_p99_sec']:.2f} | {ov['latency_max_sec']:.2f} | {ov['rtf_p50']:.3f} | {ov['fallback_count']} |",
        f"| Pre fail-fast (`#1–#{pre['count']}`) | {pre['count']} | {pre['total_audio_min']:.2f} | {pre['latency_p50_sec']:.2f} | {pre['latency_p95_sec']:.2f} | {pre['latency_p99_sec']:.2f} | {pre['latency_max_sec']:.2f} | {pre['rtf_p50']:.3f} | {pre['fallback_count']} |",
        f"| Post fail-fast (`#{pre['count'] + 1}–#{ov['count']}`) | {post['count']} | {post['total_audio_min']:.2f} | {post['latency_p50_sec']:.2f} | {post['latency_p95_sec']:.2f} | {post['latency_p99_sec']:.2f} | {post['latency_max_sec']:.2f} | {post['rtf_p50']:.3f} | {post['fallback_count']} |",
        "",
        "### Provider Distribution (All Sessions)",
        "",
        "| Provider / Model | Count | Share |",
        "|---|---:|---:|",
    ]
    total = max(1, ov["count"])
    for prov, cnt in ov["providers"].items():
        lines.append(f"| `{prov}` | {cnt} | {100.0 * cnt / total:.1f}% |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze voice-dictation history.jsonl telemetry.")
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY_PATH)
    parser.add_argument("--cutoff", type=int, default=FAIL_FAST_CUTOFF_IDX, help="0-based index splitting pre/post fail-fast")
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    args = parser.parse_args()

    rows = load_history(args.history)
    if not rows:
        print(f"No history entries found at {args.history}", file=sys.stderr)
        return 1

    report = {
        "history_path": str(args.history),
        "first_timestamp_utc": rows[0].get("timestamp_utc"),
        "last_timestamp_utc": rows[-1].get("timestamp_utc"),
        "overall": summarize_slice(rows),
        "pre_fail_fast": summarize_slice(rows[: args.cutoff]),
        "post_fail_fast": summarize_slice(rows[args.cutoff :]),
    }
    if args.format == "markdown":
        print(format_markdown(report))
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
