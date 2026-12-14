"""History reader and LLM-assisted auto-learning loop for personal dictation vocabulary."""

from __future__ import annotations

import dataclasses
import json
import re
import time
from pathlib import Path
from typing import Any

import httpx

from voice_dictation.config import (
    DEFAULT_CONFIG_DIR,
    DEFAULT_STATE_DIR,
    add_glossary_term,
    load_corrections,
    load_glossary,
    resolve_api_key,
    save_correction,
)
from voice_dictation.context import _STOPWORDS, sanitize_title
from voice_dictation.transcriber import GEMINI_API_BASE, _post_with_retry


@dataclasses.dataclass
class CorrectionSuggestion:
    wrong: str
    right: str
    reason: str = ""
    example: str = ""


@dataclasses.dataclass
class LearnSuggestions:
    new_terms: list[str]
    corrections: list[CorrectionSuggestion]
    summary: str
    analyzed_count: int
    elapsed_sec: float = 0.0


def read_history(
    *,
    state_dir: Path = DEFAULT_STATE_DIR,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Read up to the last `limit` valid dictation records from history.jsonl."""
    hist_path = state_dir / "history.jsonl"
    if not hist_path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for raw_line in hist_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        if isinstance(row, dict) and isinstance(row.get("text"), str) and row["text"].strip():
            records.append(row)
    if limit > 0:
        return records[-limit:]
    return records


def is_safe_correction_key(wrong: str, right: str) -> bool:
    """Guard against overly short or common-word replacements that cause false positives."""
    w = wrong.strip()
    r = right.strip()
    if not w or not r or w.lower() == r.lower():
        return False
    # Single-word keys must be >= 4 chars (or >= 3 chars if non-stopword/distinctive like 'srt'),
    # never a pure number, and never a common everyday Indonesian/English stopword.
    tokens = re.findall(r"[A-Za-z0-9]+", w.lower())
    if not tokens:
        return False
    if len(tokens) == 1:
        tok = tokens[0]
        if len(tok) < 4 or tok.isdigit() or tok in _STOPWORDS:
            return False
    else:
        # Multi-word phrases (e.g. "anti gravity", "gateway teleran", "kacie ya") are much safer,
        # just require total length >= 5 and not all-stopwords unless it's a known split compound.
        if len(w) < 5:
            return False
    return True


def filter_safe_suggestions(
    raw_terms: list[str],
    raw_corrections: list[CorrectionSuggestion],
    *,
    existing_glossary: list[str],
    existing_corrections: dict[str, str],
) -> tuple[list[str], list[CorrectionSuggestion]]:
    """Deduplicate and safety-filter candidate terms and corrections."""
    known_terms_lower = {t.strip().lower() for t in existing_glossary if t.strip()}
    known_corr_lower = {k.strip().lower() for k in existing_corrections if k.strip()}

    clean_terms: list[str] = []
    seen_terms: set[str] = set(known_terms_lower)
    for raw in raw_terms:
        t = str(raw).strip()
        if len(t) < 2 or len(t) > 40:
            continue
        low = t.lower()
        if low in seen_terms or low in _STOPWORDS or low in known_corr_lower:
            continue
        seen_terms.add(low)
        clean_terms.append(t)

    clean_corrs: list[CorrectionSuggestion] = []
    seen_wrong: set[str] = set(known_corr_lower)
    for item in raw_corrections:
        w = item.wrong.strip()
        r = item.right.strip()
        if not is_safe_correction_key(w, r):
            continue
        wlow = w.lower()
        if wlow in seen_wrong:
            continue
        seen_wrong.add(wlow)
        clean_corrs.append(
            CorrectionSuggestion(
                wrong=w,
                right=r,
                reason=item.reason.strip(),
                example=item.example.strip(),
            )
        )
        # Also remove the wrong spelling if it accidentally showed up in clean_terms.
        clean_terms = [t for t in clean_terms if t.lower() != wlow]

    return clean_terms, clean_corrs


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            cleaned = "\n".join(lines[1:-1]).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    raise RuntimeError(f"Failed to parse JSON from Gemini learn response: {raw_text[:200]}")


def analyze_history(
    records: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    config_dir: Path = DEFAULT_CONFIG_DIR,
) -> LearnSuggestions:
    """Analyze recent dictation transcripts with Gemini to suggest new glossary terms and safe fixes."""
    if not records:
        return LearnSuggestions(
            new_terms=[],
            corrections=[],
            summary="Belum ada histori dikte untuk dianalisis.",
            analyzed_count=0,
        )

    api_key = resolve_api_key("gemini", config_dir=config_dir)
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found; cannot run LLM history analysis")

    existing_glossary = load_glossary(config_dir=config_dir)
    existing_corrections = load_corrections(config_dir=config_dir)

    lines: list[str] = []
    for idx, rec in enumerate(records, start=1):
        txt = sanitize_title(rec.get("text", ""), max_len=280)
        app = rec.get("app_class") or ""
        prov = rec.get("provider") or ""
        meta = f"[{prov}" + (f" · {app}]" if app else "]")
        lines.append(f"{idx}. {meta} {txt}")

    history_block = "\n".join(lines)
    prompt = (
        "You are an expert Indonesian-English speech-to-text quality auditor.\n"
        "Review the user's recent dictation transcripts below and propose high-precision vocabulary upgrades.\n\n"
        f"EXISTING_GLOSSARY: {', '.join(existing_glossary)}\n"
        f"EXISTING_CORRECTIONS: {json.dumps(existing_corrections, ensure_ascii=False)}\n\n"
        "RECENT_TRANSCRIPTS:\n"
        f"{history_block}\n\n"
        "Rules:\n"
        "1. `new_terms`: Suggest proper nouns, tools, apps, models, brand/mascot/project names spoken by the user "
        "that are NOT already in EXISTING_GLOSSARY (e.g. Edlink, ComfyUI, Nemotron, Pi CLI, VTube). "
        "Do NOT include common Indonesian/English words, typos, or Whisper hallucinations.\n"
        "2. `corrections`: Suggest ONLY high-confidence, safe phonetic mishearings found in RECENT_TRANSCRIPTS "
        "(e.g. wrong='atling' -> right='Edlink', wrong='anti gravity' -> right='Antigravity', wrong='Kacie ya' -> right='Katsyaa', wrong='PCLI' -> right='Pi CLI'). "
        "CRITICAL: NEVER suggest a single short/ambiguous word (<=3 chars) or normal everyday word as `wrong` "
        "(for example NEVER map 'tie', 'p', 'b', 'v', or 'ini' — those cause false positives!).\n"
        "3. `summary`: 1-2 short sentences in casual Indonesian summarizing the main patterns found.\n"
        "Return strict JSON matching:\n"
        '{"new_terms": ["..."], "corrections": [{"wrong": "...", "right": "...", "reason": "...", "example": "..."}], "summary": "..."}'
    )

    model = cfg.get("vision", {}).get("model", "gemini-3.5-flash-lite")
    url = f"{GEMINI_API_BASE}/models/{model}:generateContent"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 1024,
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }

    t0 = time.monotonic()
    resp = _post_with_retry(url, headers=headers, json_body=payload, timeout=30.0)
    elapsed = time.monotonic() - t0
    if resp.status_code != 200:
        raise RuntimeError(f"Gemini learn HTTP {resp.status_code}: {resp.text[:200]}")

    body = resp.json()
    parts: list[str] = []
    for cand in body.get("candidates", []):
        for part in cand.get("content", {}).get("parts", []):
            if part.get("text"):
                parts.append(part["text"])
    parsed = _extract_json_object(" ".join(parts))

    raw_terms = [str(t) for t in parsed.get("new_terms", []) if isinstance(t, str)]
    raw_corrs: list[CorrectionSuggestion] = []
    for entry in parsed.get("corrections", []):
        if not isinstance(entry, dict):
            continue
        w = str(entry.get("wrong", "")).strip()
        r = str(entry.get("right", "")).strip()
        if w and r:
            raw_corrs.append(
                CorrectionSuggestion(
                    wrong=w,
                    right=r,
                    reason=str(entry.get("reason", "")),
                    example=str(entry.get("example", "")),
                )
            )

    clean_terms, clean_corrs = filter_safe_suggestions(
        raw_terms,
        raw_corrs,
        existing_glossary=existing_glossary,
        existing_corrections=existing_corrections,
    )
    summary = str(parsed.get("summary", "")).strip() or "Analisis histori selesai."
    return LearnSuggestions(
        new_terms=clean_terms,
        corrections=clean_corrs,
        summary=summary,
        analyzed_count=len(records),
        elapsed_sec=round(elapsed, 2),
    )


def apply_suggestions(
    suggestions: LearnSuggestions,
    *,
    config_dir: Path = DEFAULT_CONFIG_DIR,
    state_dir: Path = DEFAULT_STATE_DIR,
) -> tuple[list[str], list[CorrectionSuggestion]]:
    """Persist approved terms and corrections to glossary.txt and corrections.json."""
    added_terms: list[str] = []
    for term in suggestions.new_terms:
        if add_glossary_term(term, config_dir=config_dir):
            added_terms.append(term)

    added_corrs: list[CorrectionSuggestion] = []
    for item in suggestions.corrections:
        save_correction(item.wrong, item.right, config_dir=config_dir)
        added_corrs.append(item)

    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / "learn_state.json").write_text(
            json.dumps(
                {
                    "last_learned_ts": time.time(),
                    "analyzed_count": suggestions.analyzed_count,
                    "added_terms": added_terms,
                    "added_corrections": {c.wrong: c.right for c in added_corrs},
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
    except OSError:
        pass

    return added_terms, added_corrs
