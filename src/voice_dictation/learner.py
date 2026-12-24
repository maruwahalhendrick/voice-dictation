"""Fast reverse-seek history reader and LLM-assisted auto-learning loop for personal vocabulary."""

from __future__ import annotations

import contextlib, dataclasses, json, re, time
from pathlib import Path
from typing import Any

from voice_dictation.config import DEFAULT_CONFIG_DIR, DEFAULT_STATE_DIR, add_glossary_term, load_corrections, load_glossary, resolve_api_key, save_correction
from voice_dictation.context import _STOPWORDS, sanitize_title
from voice_dictation.transcriber import _gemini_generate_content

_TOKEN_RE, _JSON_OBJ_RE = re.compile(r"[A-Za-z0-9]+"), re.compile(r"\{.*\}", flags=re.DOTALL)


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


def _parse_history_line(raw: bytes | str) -> dict[str, Any] | None:
    line = (raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw).strip()
    if not line:
        return None
    try:
        row = json.loads(line)
    except Exception:
        return None
    return row if isinstance(row, dict) and isinstance(row.get("text"), str) and row["text"].strip() else None


def read_history(*, state_dir: Path = DEFAULT_STATE_DIR, limit: int = 50) -> list[dict[str, Any]]:
    """Read up to the last `limit` valid JSONL records in O(limit) via reverse chunked seek."""
    path = state_dir / "history.jsonl"
    if not path.is_file():
        return []
    if limit <= 0:
        return [r for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if (r := _parse_history_line(ln))]
    records: list[dict[str, Any]] = []
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        pos, carry = fh.tell(), b""
        while pos > 0 and len(records) < limit:
            step = min(8192, pos)
            pos -= step
            fh.seek(pos)
            lines = (fh.read(step) + carry).splitlines()
            carry, lines = (lines[0], lines[1:]) if (pos > 0 and lines) else (b"", lines)
            for raw in reversed(lines):
                if (row := _parse_history_line(raw)) is not None:
                    records.append(row)
                    if len(records) >= limit:
                        break
        if carry and len(records) < limit and (row := _parse_history_line(carry)) is not None:
            records.append(row)
    records.reverse()
    return records


def is_safe_correction_key(wrong: str, right: str) -> bool:
    w, r = wrong.strip(), right.strip()
    if not w or not r or w.lower() == r.lower():
        return False
    tokens = _TOKEN_RE.findall(w.lower())
    if not tokens:
        return False
    if len(tokens) == 1:
        tok = tokens[0]
        return len(tok) >= 4 and not tok.isdigit() and tok not in _STOPWORDS
    return len(w) >= 5 and any(t not in _STOPWORDS and len(t) >= 2 and not t.isdigit() for t in tokens)


def filter_safe_suggestions(
    raw_terms: list[str], raw_corrections: list[CorrectionSuggestion], *, existing_glossary: list[str], existing_corrections: dict[str, str]
) -> tuple[list[str], list[CorrectionSuggestion]]:
    known_corr = {k.strip().lower() for k in existing_corrections if k.strip()}
    seen_terms = {t.strip().lower() for t in existing_glossary if t.strip()} | known_corr
    clean_terms = []
    for raw in raw_terms:
        t, low = str(raw).strip(), str(raw).strip().lower()
        if 2 <= len(t) <= 40 and low not in seen_terms and low not in _STOPWORDS:
            seen_terms.add(low)
            clean_terms.append(t)
    seen_wrong, clean_corrs = set(known_corr), []
    for item in raw_corrections:
        w, r = item.wrong.strip(), item.right.strip()
        wlow = w.lower()
        if is_safe_correction_key(w, r) and wlow not in seen_wrong:
            seen_wrong.add(wlow)
            clean_corrs.append(CorrectionSuggestion(w, r, item.reason.strip(), item.example.strip()))
    return ([t for t in clean_terms if t.lower() not in seen_wrong], clean_corrs)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```") and len(lines := cleaned.splitlines()) >= 3:
        cleaned = "\n".join(lines[1:-1]).strip()
    for cand in (cleaned, m.group(0) if (m := _JSON_OBJ_RE.search(cleaned)) else ""):
        if cand:
            with contextlib.suppress(Exception):
                if isinstance(obj := json.loads(cand), dict):
                    return obj
    raise RuntimeError(f"Failed to parse JSON from Gemini learn response: {raw_text[:200]}")


def analyze_history(records: list[dict[str, Any]], cfg: dict[str, Any], *, config_dir: Path = DEFAULT_CONFIG_DIR) -> LearnSuggestions:
    if not records:
        return LearnSuggestions([], [], "Belum ada histori dikte untuk dianalisis.", 0)
    if not (api_key := resolve_api_key("gemini", config_dir=config_dir)):
        raise RuntimeError("GEMINI_API_KEY not found; cannot run LLM history analysis")
    existing_glossary, existing_corrections = load_glossary(config_dir=config_dir), load_corrections(config_dir=config_dir)
    history_block = "\n".join(
        f"{i}. [{rec.get('provider') or ''}" + (f" · {rec['app_class']}]" if rec.get("app_class") else "]") + f" {sanitize_title(rec.get('text', ''), max_len=280)}"
        for i, rec in enumerate(records, 1)
    )
    prompt = (
        f"You are an expert Indonesian-English speech-to-text quality auditor.\nEXISTING_GLOSSARY: {', '.join(existing_glossary)}\n"
        f"EXISTING_CORRECTIONS: {json.dumps(existing_corrections, ensure_ascii=False)}\n\nRECENT_TRANSCRIPTS:\n{history_block}\n\n"
        "Rules: 1) `new_terms`: proper nouns/tools/brands not in EXISTING_GLOSSARY. "
        "2) `corrections`: high-confidence safe phonetic mishearings (NEVER short <=3-char or common words). 3) `summary`: 1-2 short casual Indonesian sentences.\n"
        'Return strict JSON: {"new_terms": ["..."], "corrections": [{"wrong": "...", "right": "...", "reason": "...", "example": "..."}], "summary": "..."}'
    )
    raw, elapsed = _gemini_generate_content(cfg.get("vision", {}).get("model", "gemini-3.5-flash-lite"), api_key=api_key, parts=[{"text": prompt}], timeout=30.0, response_mime_type="application/json")
    parsed = _extract_json_object(raw)
    raw_terms = [t for t in parsed.get("new_terms", []) if isinstance(t, str)]
    raw_corrs = [CorrectionSuggestion(w, r, str(e.get("reason", "")), str(e.get("example", ""))) for e in parsed.get("corrections", []) if isinstance(e, dict) and (w := str(e.get("wrong", "")).strip()) and (r := str(e.get("right", "")).strip())]
    clean_terms, clean_corrs = filter_safe_suggestions(raw_terms, raw_corrs, existing_glossary=existing_glossary, existing_corrections=existing_corrections)
    return LearnSuggestions(clean_terms, clean_corrs, str(parsed.get("summary", "")).strip() or "Analisis histori selesai.", len(records), round(elapsed, 2))


def apply_suggestions(suggestions: LearnSuggestions, *, config_dir: Path = DEFAULT_CONFIG_DIR, state_dir: Path = DEFAULT_STATE_DIR) -> tuple[list[str], list[CorrectionSuggestion]]:
    added_terms = [t for t in suggestions.new_terms if add_glossary_term(t, config_dir=config_dir)]
    added_corrs = []
    for item in suggestions.corrections:
        save_correction(item.wrong, item.right, config_dir=config_dir)
        added_corrs.append(item)
    with contextlib.suppress(OSError):
        state_dir.mkdir(parents=True, exist_ok=True)
        payload = {"last_learned_ts": time.time(), "analyzed_count": suggestions.analyzed_count, "added_terms": added_terms, "added_corrections": {c.wrong: c.right for c in added_corrs}}
        (state_dir / "learn_state.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return added_terms, added_corrs
