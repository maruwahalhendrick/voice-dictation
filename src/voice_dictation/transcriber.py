"""Multi-provider speech transcription adapters (Gemini REST, NVIDIA NIM, OpenAI Whisper, Local Whisper)."""

from __future__ import annotations

import base64, contextlib, dataclasses, json, re, shutil, subprocess, time
from pathlib import Path
from typing import Any, Iterator

from voice_dictation.config import apply_corrections, resolve_api_key

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
AUDIO_MIME_TYPES = {
    ".wav": "audio/wav", ".ogg": "audio/ogg", ".oga": "audio/ogg", ".opus": "audio/ogg",
    ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".mp4": "audio/mp4", ".flac": "audio/flac",
    ".webm": "audio/webm", ".aac": "audio/aac",
}
_WHISPER_HALLUCINATIONS = frozenset({
    "terima kasih telah menonton", "terima kasih sudah menonton", "terima kasih telah menyaksikan",
    "terima kasih sudah menyaksikan", "terima kasih telah menonton video ini", "terima kasih banyak telah menonton",
    "terima kasih", "sampai jumpa di video selanjutnya", "jangan lupa subscribe", "jangan lupa like dan subscribe",
    "selamat menikmati", "thank you for watching", "thanks for watching", "thank you for watching this video",
    "please subscribe", "like and subscribe", "subtitles by the amara org community", "amara org",
})
_WHISPER_REPEAT_WORDS = frozenset({
    "hai", "halo", "hi", "hello", "ya", "yeah", "oke", "ok", "oh", "hmm", "uh", "um", "terima",
})
_FILLER_RE = re.compile(
    r"(?<![-\w])(?:ee+|emm+|hmm+|hm+|mmm+|uh+|uhh+|um+|umm+|err+|ooh+|oh|anu|"
    r"eh+(?!\s*[,;:.]?\s*(?:enggak|nggak|gak|bukan|batal|salah|tunggu)\b))(?![-\w])",
    flags=re.IGNORECASE,
)
_MID_FILLER_COMMA_RE = re.compile(
    r"(?<=[^\s,.!?;:])\s+(?:ee+|emm+|hmm+|hm+|mmm+|uh+|uhh+|um+|umm+|err+|ooh+|oh|anu|"
    r"eh+(?!\s*[,;:.]?\s*(?:enggak|nggak|gak|bukan|batal|salah|tunggu)\b))\s*,\s*",
    flags=re.IGNORECASE,
)
_LEAD_E_FILLER_RE = re.compile(r"(?:^|(?<=[.!?]\s))e\s*,\s*(?=[a-z])", flags=re.IGNORECASE)
_COOLDOWN_SEC = 300.0
_RATE_LIMIT_COOLDOWN_SEC = 1200.0
_DUP_WORD_RE = re.compile(r"(?<![-\w])([^\W\d_]+)(?:(?:\s+|,\s+)\1)+(?![-\w])", flags=re.IGNORECASE)
_DUP_HYPHEN_RE = re.compile(r"(?<![-\w])([^\W\d_]+-[^\W\d_]+)(?:(?:\s+|,\s+)\1)+(?![-\w])", flags=re.IGNORECASE)
_DUP_PHRASE_RE = re.compile(r"(?<![-\w])([^\W\d_]+(?:\s+[^\W\d_]+){1,2})(?:(?:\s+|,\s+)\1)+(?![-\w])", flags=re.IGNORECASE)
_PHRASE_REPEAT_RE = re.compile(r"(?<![-\w])([^\W\d_]+\s+[^\W\d_]+)(?:[\s,]+[^\W\d_]+){0,3}[\s,]+\1(?![-\w])", flags=re.IGNORECASE)
_REDUPLICATION_ALLOWLIST = frozenset({
    "masing", "hati", "tiba", "macam", "rata", "lain", "kira", "bener", "benar", "pelan", "sama", "lama", "satu",
})
_LEAD_FILLER_CAP_RE = re.compile(
    r"((?:^|[.!?]\s+)(?:(?:ee+|emm+|hmm+|hm+|mmm+|uh+|uhh+|um+|umm+|err+|ooh+|oh|anu|"
    r"eh+(?!\s*[,;:.]?\s*(?:enggak|nggak|gak|bukan|batal|salah|tunggu)\b))\s*[,.;:!?]*\s*)+)([a-z])",
    flags=re.IGNORECASE,
)
_DUP_PUNCT_RE = re.compile(r"([.!?])\s+[.!?]+(?=\s|$)")
_SENT_START_PUNCT_RE = re.compile(r"(?:^|(?<=\s))([.!?])\s+[.!?]+")
_LEAD_ANY_PUNCT_RE = re.compile(r"^\s*[,.;:!?]+\s*")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.!?;:](?!\w))")
_MULTI_COMMA_RE = re.compile(r"(?:,\s*){2,}")
_SENT_COMMA_RE = re.compile(r"([.!?])\s*,+\s*")
_COMMA_BEFORE_END_RE = re.compile(r"\s*[,;:]+\s*([.!?])")
_LEAD_PUNCT_RE = re.compile(r"^\s*[,;:]+\s*")
_TRAIL_PUNCT_RE = re.compile(r"\s*[,;:]+\s*$")
_NON_WORD_RE, _WS_RE = re.compile(r"[^\w\s]"), re.compile(r"\s+")
_NEGATIONS = frozenset({"not", "no", "never", "dont", "don't", "jangan", "tidak", "bukan", "gak", "nggak"})
_LOCAL_WHISPER_SCRIPT = (
    "import json, sys; from faster_whisper import WhisperModel\n"
    "md, ap, ct, th, ip = sys.argv[1:6]\n"
    "m = WhisperModel(md, device='cpu', compute_type=ct, cpu_threads=int(th))\n"
    "segs, _ = m.transcribe(ap, beam_size=1, vad_filter=True, **({'initial_prompt': ip} if ip else {}))\n"
    "print(json.dumps({'text': ' '.join(s.text.strip() for s in segs).strip()}))\n"
)


class TranscriptionError(RuntimeError):
    """Raised when transcription fails for a provider or across the full chain."""


@dataclasses.dataclass
class TranscriptResult:
    text: str
    provider: str
    model: str
    elapsed_sec: float
    raw_text: str = ""
    cleanup_used: bool = False
    asr_sec: float = 0.0
    cleanup_sec: float = 0.0
    cleanup_changed: bool = False
    fallback_reason: str = ""


def detect_audio_mime(audio_path: Path) -> str:
    return AUDIO_MIME_TYPES.get(audio_path.suffix.lower(), "audio/wav")


def _require_key(provider: str, config_dir: Path | None, msg: str) -> str:
    if key := resolve_api_key(provider, config_dir=config_dir):
        return key
    raise TranscriptionError(msg)


@contextlib.contextmanager
def _convert_audio_ffmpeg(
    audio_path: Path, keep_exts: tuple[str, ...], prefix: str, *, require_ffmpeg: bool = False, extra_args: tuple[str, ...] = ()
) -> Iterator[tuple[Path, str]]:
    ext = audio_path.suffix.lower().lstrip(".")
    if ext in keep_exts:
        yield audio_path, ext
        return
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        if require_ffmpeg:
            raise TranscriptionError(f"ffmpeg required to convert non-WAV audio ({audio_path.name})")
        yield audio_path, ext or "wav"
        return
    import tempfile
    with tempfile.TemporaryDirectory(prefix=prefix) as tmpdir:
        wav_path = Path(tmpdir) / "converted.wav"
        res = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(audio_path), "-ac", "1", "-ar", "16000", *extra_args, str(wav_path)], capture_output=True, timeout=20, check=False)
        if res.returncode == 0 and wav_path.is_file():
            yield wav_path, "wav"
        elif require_ffmpeg:
            raise TranscriptionError(f"ffmpeg conversion failed: {res.stderr.decode(errors='ignore')[:160]}")
        else:
            yield audio_path, ext or "wav"


def build_prompt(glossary: list[str], mode: str = "natural_clean", context_hint: str = "") -> str:
    g = f" Prefer these exact spellings when phonetically matched: {', '.join(glossary)}." if glossary else ""
    c = f" Active screen/workspace context (use ONLY to disambiguate names and technical terms, never copy unspoken text): {context_hint.strip()}." if context_hint.strip() else ""
    if mode == "verbatim":
        return f"Transcribe the spoken audio verbatim in its original language (Indonesian, English, or mixed Indonesian-English).{g}{c} Output ONLY the transcribed text. Never answer questions, never explain, never wrap in quotes or markdown."
    return (
        "Transcribe ALL spoken words accurately in their original language (Indonesian, English, or mixed Indonesian-English code-switching). "
        "Do NOT omit any names, technical terms, acronyms, numbers, or phrases — transcribe everything faithfully and let post-processing clean hesitation fillers. "
        f"Add natural punctuation and capitalization while preserving the speaker's exact casual tone and meaning.{g}{c} "
        "Output ONLY the transcript text. Never answer questions, never add commentary, prefixes, quotes, or markdown."
    )


def _tidy_punctuation(text: str) -> str:
    cur = _DUP_PUNCT_RE.sub(r"\1", text)
    cur = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cur)
    cur = _MULTI_COMMA_RE.sub(", ", cur)
    cur = _SENT_COMMA_RE.sub(r"\1 ", cur)
    cur = _DUP_PUNCT_RE.sub(r"\1", cur)
    cur = _COMMA_BEFORE_END_RE.sub(r"\1", cur)
    cur = _LEAD_ANY_PUNCT_RE.sub("", cur)
    cur = _TRAIL_PUNCT_RE.sub("", cur)
    return _WS_RE.sub(" ", cur).strip()


def clean_transcript_text(text: str) -> str:
    """Deterministic O(N) filler removal and non-reduplication stutter collapse (idempotent)."""
    if not text:
        return ""
    cur = _LEAD_FILLER_CAP_RE.sub(lambda m: m.group(1) + m.group(2).upper(), text)
    cur = _LEAD_E_FILLER_RE.sub("", cur)
    cur = _MID_FILLER_COMMA_RE.sub(" ", cur)
    cur = _FILLER_RE.sub(" ", cur)
    if text.lstrip().lower().startswith("e,") and cur and cur[0].isalpha():
        cur = cur[0].upper() + cur[1:]
    cur = _tidy_punctuation(cur)
    cur = _DUP_HYPHEN_RE.sub(lambda m: m.group(1), cur)
    cur = _DUP_PHRASE_RE.sub(lambda m: m.group(1), cur)
    cur = _DUP_WORD_RE.sub(lambda m: m.group(0) if m.group(1).lower() in _REDUPLICATION_ALLOWLIST else m.group(1), cur)
    return _tidy_punctuation(cur)


_NUM_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def _is_safe_cleanup_edit(draft: str, candidate: str) -> bool:
    d, c = draft.strip(), candidate.strip()
    if not d or not c:
        return False
    if d == c:
        return True
    dw = [w.lower().strip(".,!?;:\"'()") for w in d.split()]
    cw = [w.lower().strip(".,!?;:\"'()") for w in c.split()]
    if len(cw) > len(dw) + max(3, int(len(dw) * 0.25)) or len(cw) < max(2, int(len(dw) * 0.45)):
        return False
    if bool(_NEGATIONS & set(dw)) != bool(_NEGATIONS & set(cw)):
        return False
    draft_nums = set(_NUM_TOKEN_RE.findall(d))
    if draft_nums and not draft_nums.issubset(_NUM_TOKEN_RE.findall(c)):
        return False
    import difflib
    return difflib.SequenceMatcher(None, d.lower(), c.lower()).ratio() >= 0.45


def _needs_llm_cleanup(text: str, *, min_words: int = 24) -> bool:
    """Only invoke the second LLM pass for long/rambling speech or repeated multi-word phrases."""
    return len(text.split()) >= min_words or bool(_PHRASE_REPEAT_RE.search(text))


def _cleanup_transcript_with_llm(draft_text: str, glossary: list[str], cfg: dict[str, Any], *, config_dir: Path | None = None, context_hint: str = "") -> tuple[str, float, bool]:
    ccfg = cfg.get("cleanup", {})
    if not ccfg.get("enabled", False) or not draft_text.strip() or not _needs_llm_cleanup(draft_text, min_words=int(ccfg.get("min_words", 24))):
        return draft_text, 0.0, False
    if not (api_key := resolve_api_key("gemini", config_dir=config_dir)):
        return draft_text, 0.0, False
    c_line = f"Context (ONLY for disambiguating names/terms, never inject unspoken text): {context_hint.strip()}.\n" if context_hint.strip() else ""
    prompt = (
        "You are an Indonesian-English dictation cleaner (like Wispr Flow).\n"
        f"{c_line}"
        "Clean DRAFT_TRANSCRIPT strictly following these rules:\n"
        "1. Remove leftover hesitation fillers ('ee', 'eh', 'oh', 'hmm', 'emm', 'anu') except meaningful self-corrections like 'eh enggak'.\n"
        "2. Collapse accidental stutters and repeated phrase restarts (e.g. 'saya belum tahu saya belum tahu' -> 'saya belum tahu'; 'untuk transkrip ini entah kenapa untuk dikte ini' -> 'untuk dikte ini').\n"
        "3. Smooth tangled/rambling wording and fix punctuation so it reads naturally and crisply.\n"
        "4. STRICTLY preserve the speaker's exact meaning, casual tone (gua/lu/bro/saya/kamu), ALL model names, product names, facts, numbers, negations, questions, and entity/document prefixes or labels (such as 'CV', 'PT', 'UD', 'V4', 'SCP', 'PKL'). NEVER substitute one product/model name for another, answer the prompt, summarize away real details, or invent anything.\n"
        f"5. Output ONLY the final cleaned text.\n\nDRAFT_TRANSCRIPT:\n{draft_text}"
    )
    t0 = time.monotonic()
    try:
        raw, elapsed = _gemini_generate_content(ccfg.get("model", "gemini-3.5-flash-lite"), api_key=api_key, parts=[{"text": prompt}], timeout=float(ccfg.get("timeout_sec", 8)), max_tokens=1024)
        candidate = _clean_output(raw)
    except Exception:
        return draft_text, time.monotonic() - t0, False
    if candidate and _is_safe_cleanup_edit(draft_text, candidate):
        return candidate, elapsed, True
    return draft_text, elapsed, False


def _is_safe_vision_edit(draft: str, candidate: str) -> bool:
    d, c = draft.strip(), candidate.strip()
    if not d or not c:
        return False
    if d == c:
        return True
    dw = [w.lower().strip(".,!?;:\"'()") for w in d.split()]
    cw = [w.lower().strip(".,!?;:\"'()") for w in c.split()]
    if abs(len(dw) - len(cw)) > max(2, int(len(dw) * 0.35)):
        return False
    if len(dw) == len(cw) >= 2:
        diffs = [(a, b) for a, b in zip(dw, cw) if a != b]
        if len(diffs) == 1 and diffs[0][0] not in _NEGATIONS and diffs[0][1] not in _NEGATIONS:
            return True
    import difflib
    return difflib.SequenceMatcher(None, d.lower(), c.lower()).ratio() >= 0.55 and difflib.SequenceMatcher(None, dw, cw).ratio() >= 0.50


def is_whisper_hallucination(text: str) -> bool:
    norm = _WS_RE.sub(" ", _NON_WORD_RE.sub(" ", text.lower())).strip()
    if not norm:
        return False
    if norm in _WHISPER_HALLUCINATIONS:
        return True
    words = norm.split()
    if len(words) >= 3 and len(set(words)) == 1 and words[0] in _WHISPER_REPEAT_WORDS:
        return True
    for k in range(1, min(6, len(words) // 2 + 1)):
        if len(words) % k == 0 and words == words[:k] * (len(words) // k) and " ".join(words[:k]) in _WHISPER_HALLUCINATIONS:
            return True
    return False


def _clean_output(text: str) -> str:
    cur = text.strip()
    for _ in range(8):
        prev = cur
        if cur.startswith("```") and cur.endswith("```") and len(lines := cur.splitlines()) >= 3:
            cur = "\n".join(lines[1:-1]).strip()
        if len(cur) >= 2 and cur[0] == cur[-1] and cur[0] in ('"', "'"):
            cur = cur[1:-1].strip()
        if cur == prev:
            break
    return cur


def _adaptive_read_timeout(audio_path: Path, max_timeout: float) -> float:
    """Scale read timeout for 16kHz mono PCM WAV so short clips fail fast without starving long clips."""
    if audio_path.suffix.lower() != ".wav":
        return max_timeout
    try:
        size = audio_path.stat().st_size
    except OSError:
        return max_timeout
    est_sec = max(0.0, (size - 44) / 32000.0)
    return min(max_timeout, max(15.0, est_sec * 0.5 + 12.0))


def _post_with_retry(url: str, *, headers: dict[str, str], timeout: float, json_body: dict[str, Any] | None = None, data: dict[str, Any] | None = None, files: dict[str, Any] | None = None) -> Any:
    import httpx
    req_timeout = httpx.Timeout(timeout, connect=min(5.0, timeout), write=min(10.0, timeout), pool=min(5.0, timeout))
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            resp = httpx.post(url, headers=headers, data=data, files=files, timeout=req_timeout) if files is not None else httpx.post(url, headers=headers, json=json_body, timeout=req_timeout)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                time.sleep(0.4)
                continue
            return resp
        except httpx.TimeoutException as exc:
            # Fail fast on timeout so fallback runs immediately instead of double-stalling.
            raise TranscriptionError(f"Network timeout: {exc}") from exc
        except httpx.TransportError as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.4)
                continue
            raise TranscriptionError(f"Network error: {exc}") from exc
    raise TranscriptionError(f"Request failed: {last_exc}")


def _gemini_generate_content(model: str, *, api_key: str, parts: list[dict[str, Any]], timeout: float, max_tokens: int = 1024, response_mime_type: str | None = None) -> tuple[str, float]:
    gen_cfg: dict[str, Any] = {"temperature": 0, "maxOutputTokens": max_tokens, **({"responseMimeType": response_mime_type} if response_mime_type else {})}
    payload = {"contents": [{"role": "user", "parts": parts}], "generationConfig": gen_cfg}
    t0 = time.monotonic()
    resp = _post_with_retry(f"{GEMINI_API_BASE}/models/{model}:generateContent", headers={"Content-Type": "application/json", "x-goog-api-key": api_key}, json_body=payload, timeout=timeout)
    elapsed = time.monotonic() - t0
    if resp.status_code != 200:
        raise TranscriptionError(f"Gemini generateContent HTTP {resp.status_code}: {resp.text[:200]}")
    texts = [p["text"] for cand in resp.json().get("candidates", []) for p in cand.get("content", {}).get("parts", []) if p.get("text")]
    return " ".join(texts), elapsed


def _refine_transcript_with_vision(draft_text: str, image_path: Path, glossary: list[str], cfg: dict[str, Any], *, config_dir: Path | None = None) -> tuple[str, float]:
    if not draft_text.strip() or not image_path.is_file() or not (api_key := resolve_api_key("gemini", config_dir=config_dir)):
        return draft_text, 0.0
    vcfg = cfg.get("vision", {})
    prompt = (
        f"You are a strict proper-noun spelling corrector for speech-to-text.\n{f'Known glossary terms: {', '.join(glossary)}.\n' if glossary else ''}"
        "Compare DRAFT_TRANSCRIPT against visible names, filenames, UI identifiers, and technical terms in the screenshot:\n"
        "1. ONLY fix phonetic misspellings of proper nouns ALREADY spoken in DRAFT_TRANSCRIPT and visible in the screenshot.\n"
        "2. NEVER copy unrelated sentences, translate, answer, add, or drop words.\n"
        f"3. If nothing needs correction, return DRAFT_TRANSCRIPT verbatim. Output ONLY the final text.\n\nDRAFT_TRANSCRIPT:\n{draft_text}"
    )
    parts = [{"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(image_path.read_bytes()).decode("ascii")}}, {"text": prompt}]
    t0 = time.monotonic()
    try:
        raw, elapsed = _gemini_generate_content(vcfg.get("model", "gemini-3.5-flash-lite"), api_key=api_key, parts=parts, timeout=float(vcfg.get("timeout_sec", 20)), max_tokens=512)
        candidate = _clean_output(raw)
    except Exception:
        return draft_text, time.monotonic() - t0
    return (candidate, elapsed) if candidate and _is_safe_vision_edit(draft_text, candidate) else (draft_text, elapsed)


def _call_gemini_model(model: str, *, api_key: str, audio_b64: str, mime_type: str, prompt: str, timeout: float) -> TranscriptResult:
    if "transcribe" in model:
        payload = {"model": model, "stream": False, "store": False, "input": [{"type": "audio", "mime_type": mime_type, "data": audio_b64}, {"type": "text", "text": prompt}]}
        t0 = time.monotonic()
        resp = _post_with_retry(f"{GEMINI_API_BASE}/interactions", headers={"Content-Type": "application/json", "x-goog-api-key": api_key}, json_body=payload, timeout=timeout)
        elapsed = time.monotonic() - t0
        if resp.status_code != 200:
            raise TranscriptionError(f"Gemini interactions HTTP {resp.status_code}: {resp.text[:200]}")
        body = resp.json()
        parts = [it["text"] for st in body.get("steps", []) for it in st.get("content", []) if it.get("type") == "text" and it.get("text")] or [o["text"] for o in body.get("outputs", []) if o.get("text")]
        text = _clean_output(" ".join(parts))
    else:
        raw, elapsed = _gemini_generate_content(model, api_key=api_key, parts=[{"inline_data": {"mime_type": mime_type, "data": audio_b64}}, {"text": prompt}], timeout=timeout)
        text = _clean_output(raw)
    if not text:
        raise TranscriptionError(f"Gemini ({model}) returned empty transcript")
    return TranscriptResult(text, "gemini", model, elapsed)


def read_model_cooldowns(state_dir: Path | None) -> dict[str, float]:
    if state_dir is None or not (path := state_dir / "model_cooldown.json").is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    now = time.time()
    return {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float)) and v > now} if isinstance(raw, dict) else {}


def _set_model_cooldown(state_dir: Path | None, model: str, seconds: float = _COOLDOWN_SEC) -> None:
    if state_dir is None:
        return
    with contextlib.suppress(OSError):
        state_dir.mkdir(parents=True, exist_ok=True)
        cur = read_model_cooldowns(state_dir)
        cur[model] = time.time() + seconds
        (state_dir / "model_cooldown.json").write_text(json.dumps(cur), encoding="utf-8")


def _transcribe_gemini(audio_path: Path, glossary: list[str], cfg: dict[str, Any], model_override: str | None = None, config_dir: Path | None = None, context_hint: str = "", state_dir: Path | None = None) -> TranscriptResult:
    api_key = _require_key("gemini", config_dir, "GEMINI_API_KEY not found in env, .env, or keyring")
    gcfg = cfg["gemini"]
    model = model_override or gcfg["model"]
    timeout = _adaptive_read_timeout(audio_path, float(gcfg.get("timeout_sec", 45)))
    fb = gcfg.get("transcribe_model")
    prompt = build_prompt(glossary, mode=gcfg.get("mode", "natural_clean"), context_hint=context_hint)
    audio_b64, mime = base64.b64encode(audio_path.read_bytes()).decode("ascii"), detect_audio_mime(audio_path)
    if model_override is None and fb and fb != model and model in read_model_cooldowns(state_dir):
        res = _call_gemini_model(fb, api_key=api_key, audio_b64=audio_b64, mime_type=mime, prompt=prompt, timeout=timeout)
        return dataclasses.replace(res, fallback_reason=f"{model} cooldown")
    try:
        return _call_gemini_model(model, api_key=api_key, audio_b64=audio_b64, mime_type=mime, prompt=prompt, timeout=timeout)
    except TranscriptionError as exc:
        if model_override is not None or not fb or fb == model:
            raise
        reason = f"{model}: {str(exc)[:100]}"
        msg = str(exc)
        if "HTTP 429" in msg:
            _set_model_cooldown(state_dir, model, seconds=_RATE_LIMIT_COOLDOWN_SEC)
        elif any(tok in msg for tok in ("HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "Network error", "Network timeout")):
            _set_model_cooldown(state_dir, model, seconds=_COOLDOWN_SEC)
        try:
            res = _call_gemini_model(fb, api_key=api_key, audio_b64=audio_b64, mime_type=mime, prompt=prompt, timeout=timeout)
            return dataclasses.replace(res, fallback_reason=reason)
        except Exception as fb_exc:
            raise TranscriptionError(f"{exc} | fallback {fb}: {fb_exc}") from fb_exc


def _transcribe_nvidia(audio_path: Path, glossary: list[str], cfg: dict[str, Any], model_override: str | None = None, config_dir: Path | None = None, context_hint: str = "") -> TranscriptResult:
    api_key = _require_key("nvidia", config_dir, "NVIDIA_API_KEY not found in env, .env, or ~/.hermes/.env")
    ncfg = cfg["nvidia"]
    base_url, model = ncfg.get("base_url", "https://integrate.api.nvidia.com/v1").rstrip("/"), model_override or ncfg["model"]
    prompt = build_prompt(glossary, mode=cfg["gemini"].get("mode", "natural_clean"), context_hint=context_hint)
    with _convert_audio_ffmpeg(audio_path, ("wav", "mp3"), "vd-conv-") as (ready, fmt):
        payload = {
            "model": model, "max_tokens": 512, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": bool(ncfg.get("enable_thinking", False))},
            "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "input_audio", "input_audio": {"data": base64.b64encode(ready.read_bytes()).decode("ascii"), "format": fmt}}]}],
        }
        t0 = time.monotonic()
        resp = _post_with_retry(f"{base_url}/chat/completions", headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}, json_body=payload, timeout=float(ncfg.get("timeout_sec", 25)))
        elapsed = time.monotonic() - t0
    if resp.status_code != 200:
        raise TranscriptionError(f"NVIDIA NIM HTTP {resp.status_code}: {resp.text[:200]}")
    choices = resp.json().get("choices", [])
    if not (text := _clean_output(choices[0].get("message", {}).get("content") or "" if choices else "")):
        raise TranscriptionError(f"NVIDIA NIM ({model}) returned empty transcript")
    return TranscriptResult(text, "nvidia", model, elapsed)


def _pb_varint(n: int) -> bytes:
    if n < 0:
        raise ValueError(f"Protobuf varint requires non-negative int, got {n}")
    if n < 0x80:
        return bytes((n,))
    out = bytearray()
    while n >= 0x80:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _encode_riva_recognize_request(pcm: bytes, *, sample_rate: int, channels: int, language: str) -> bytes:
    lang = language.encode("utf-8")
    cfg = b"\x08\x01\x10" + _pb_varint(sample_rate) + b"\x1a" + _pb_varint(len(lang)) + lang + b"\x20\x01\x30\x01\x40" + _pb_varint(channels)
    return b"\x0a" + _pb_varint(len(cfg)) + cfg + b"\x12" + _pb_varint(len(pcm)) + pcm


def _decode_riva_recognize_response(buf: bytes) -> str:
    """Fast bounded protobuf decoder (max 10-byte varint, strict slice bounds, total on arbitrary bytes)."""
    def _spans(data: bytes, start: int, end: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        idx = start
        while idx < end:
            tag = shift = 0
            while idx < end and shift < 70:
                b = data[idx]; idx += 1; tag |= (b & 0x7F) << shift
                if b < 0x80:
                    break
                shift += 7
            else:
                return out
            wt = tag & 7
            if wt == 0:
                shift = 0
                while idx < end and shift < 70:
                    b = data[idx]; idx += 1
                    if b < 0x80:
                        break
                    shift += 7
                else:
                    return out
            elif wt == 2:
                ln = shift = 0
                while idx < end and shift < 70:
                    b = data[idx]; idx += 1; ln |= (b & 0x7F) << shift
                    if b < 0x80:
                        break
                    shift += 7
                else:
                    return out
                if ln > end - idx:
                    return out
                if (tag >> 3) == 1:
                    out.append((idx, idx + ln))
                idx += ln
            elif wt in (1, 5):
                step = 8 if wt == 1 else 4
                if step > end - idx:
                    return out
                idx += step
            else:
                return out
        return out

    transcripts: list[str] = []
    for s1, e1 in _spans(buf, 0, len(buf)):
        for s2, e2 in _spans(buf, s1, e1):
            for s3, e3 in _spans(buf, s2, e2):
                if t := buf[s3:e3].decode("utf-8", errors="replace").strip():
                    transcripts.append(t)
                break
            break
    return " ".join(transcripts).strip()


def _finalize_whisper(raw: str, provider: str, model: str, elapsed: float) -> TranscriptResult:
    text = _clean_output(raw)
    if not text:
        raise TranscriptionError(f"{provider} ({model}) returned empty transcript")
    if is_whisper_hallucination(text):
        raise TranscriptionError(f"{provider} hallucination filtered: {text!r}")
    return TranscriptResult(text, provider, model, elapsed)


def _transcribe_nvidia_whisper(audio_path: Path, glossary: list[str], cfg: dict[str, Any], model_override: str | None = None, config_dir: Path | None = None) -> TranscriptResult:
    try:
        import grpc, wave
    except ImportError as exc:
        raise TranscriptionError("grpc package is required for nvidia-whisper") from exc
    api_key = _require_key("nvidia-whisper", config_dir, "NVIDIA_API_KEY not found in env, .env, or ~/.hermes/.env")
    nwcfg = cfg.get("nvidia_whisper", {})
    lang = nwcfg.get("language", "id")
    with _convert_audio_ffmpeg(audio_path, ("wav",), "vd-riva-", require_ffmpeg=True, extra_args=("-c:a", "pcm_s16le")) as (wav_p, _):
        with wave.open(str(wav_p), "rb") as wf:
            req = _encode_riva_recognize_request(wf.readframes(wf.getnframes()), sample_rate=wf.getframerate(), channels=wf.getnchannels(), language=lang)
    t0 = time.monotonic()
    with grpc.secure_channel(nwcfg.get("grpc_target", "grpc.nvcf.nvidia.com:443"), grpc.ssl_channel_credentials()) as chan:
        call = chan.unary_unary("/nvidia.riva.asr.RivaSpeechRecognition/Recognize", request_serializer=lambda x: x, response_deserializer=lambda x: x)
        try:
            resp = call(req, metadata=[("function-id", model_override or nwcfg.get("function_id", "b702f636-f60c-4a3d-a6f4-f3568c13bd7d")), ("authorization", f"Bearer {api_key}")], timeout=float(nwcfg.get("timeout_sec", 20)))
        except grpc.RpcError as exc:
            raise TranscriptionError(f"NVIDIA NIM Whisper gRPC {exc.code()}: {exc.details()}") from exc
    return _finalize_whisper(_decode_riva_recognize_response(resp), "nvidia-whisper", f"openai/whisper-large-v3 ({lang})", time.monotonic() - t0)


def _transcribe_openai_whisper(audio_path: Path, glossary: list[str], cfg: dict[str, Any], model_override: str | None = None, config_dir: Path | None = None) -> TranscriptResult:
    wcfg = cfg.get("openai_whisper", {})
    if not (base_url := (wcfg.get("base_url") or "").rstrip("/")):
        raise TranscriptionError("openai_whisper.base_url is not configured")
    api_key = _require_key("openai-whisper", config_dir, "OPENAI_WHISPER_API_KEY not configured")
    model = model_override or wcfg.get("model", "whisper-large-v3-turbo")
    form = {"model": model, "response_format": "json", **({"language": str(wcfg["language"])} if wcfg.get("language") else {}), **({"prompt": ", ".join(glossary)} if glossary else {})}
    t0 = time.monotonic()
    with open(audio_path, "rb") as fh:
        resp = _post_with_retry(f"{base_url}/audio/transcriptions", headers={"Authorization": f"Bearer {api_key}"}, data=form, files={"file": (audio_path.name, fh, "audio/wav")}, timeout=float(wcfg.get("timeout_sec", 20)))
    elapsed = time.monotonic() - t0
    if resp.status_code != 200:
        raise TranscriptionError(f"OpenAI Whisper HTTP {resp.status_code}: {resp.text[:200]}")
    return _finalize_whisper(resp.json().get("text", ""), "openai-whisper", model, elapsed)


def _transcribe_local_whisper(audio_path: Path, glossary: list[str], cfg: dict[str, Any], model_override: str | None = None, config_dir: Path | None = None) -> TranscriptResult:
    lcfg = cfg["local_whisper"]
    py_bin, model_dir = Path(lcfg["python_bin"]), Path(model_override or lcfg["model_dir"])
    if not py_bin.is_file() or not model_dir.is_dir():
        raise TranscriptionError(f"Local whisper missing: python={py_bin}, model={model_dir}")
    t0 = time.monotonic()
    res = subprocess.run([str(py_bin), "-c", _LOCAL_WHISPER_SCRIPT, str(model_dir), str(audio_path), str(lcfg.get("compute_type", "int8")), str(lcfg.get("cpu_threads", 4)), ", ".join(glossary)], capture_output=True, text=True, timeout=float(lcfg.get("timeout_sec", 60)), check=False)
    elapsed = time.monotonic() - t0
    if res.returncode != 0:
        raise TranscriptionError(f"Local whisper failed: {res.stderr.strip()[:200]}")
    try:
        raw = json.loads(res.stdout.strip().splitlines()[-1]).get("text", "")
    except Exception as exc:
        raise TranscriptionError(f"Local whisper parse error: {exc}") from exc
    return _finalize_whisper(raw, "local-whisper", model_dir.name, elapsed)


def transcribe_with_provider(
    provider: str, audio_path: Path, glossary: list[str], cfg: dict[str, Any],
    model_override: str | None = None, config_dir: Path | None = None, context_hint: str = "",
    corrections: dict[str, str] | None = None, image_path: Path | None = None,
    state_dir: Path | None = None,
) -> TranscriptResult:
    adapters = {"gemini": _transcribe_gemini, "nvidia-whisper": _transcribe_nvidia_whisper, "nvidia": _transcribe_nvidia, "openai-whisper": _transcribe_openai_whisper, "local-whisper": _transcribe_local_whisper}
    if (adapter := adapters.get(provider)) is None:
        raise TranscriptionError(f"Unknown provider: {provider}")
    kw: dict[str, Any] = {
        "model_override": model_override, "config_dir": config_dir,
        **({"context_hint": context_hint} if provider in ("gemini", "nvidia") and context_hint else {}),
        **({"state_dir": state_dir} if provider == "gemini" else {}),
    }
    result = adapter(audio_path, glossary, cfg, **kw)
    raw_text = result.text
    asr_sec = result.elapsed_sec
    cleanup_sec = 0.0
    cleanup_used = False
    cleanup_changed = False
    if cfg.get("gemini", {}).get("mode", "natural_clean") != "verbatim":
        pre_llm = clean_transcript_text(result.text)
        if not pre_llm:
            raise TranscriptionError(f"{provider} ({result.model}) transcript contained only hesitation fillers")
        text, cleanup_sec, cleanup_used = _cleanup_transcript_with_llm(pre_llm, glossary, cfg, config_dir=config_dir, context_hint=context_hint)
        if cleanup_used:
            text = clean_transcript_text(text) or text
            cleanup_changed = text != pre_llm
        result = dataclasses.replace(
            result, text=text, elapsed_sec=asr_sec + cleanup_sec, raw_text=raw_text if text != raw_text else "",
            cleanup_used=cleanup_used, asr_sec=asr_sec, cleanup_sec=cleanup_sec, cleanup_changed=cleanup_changed,
        )
    if image_path is not None and image_path.is_file():
        refined, vsec = _refine_transcript_with_vision(result.text, image_path, glossary, cfg, config_dir=config_dir)
        result = dataclasses.replace(result, text=refined, elapsed_sec=result.elapsed_sec + vsec)
    if corrections:
        final_text = apply_corrections(result.text, corrections)
        result = dataclasses.replace(result, text=final_text, raw_text=raw_text if final_text != raw_text else result.raw_text)
    return result


def transcribe_audio(
    audio_path: Path, glossary: list[str], cfg: dict[str, Any],
    provider_override: str | None = None, model_override: str | None = None, config_dir: Path | None = None,
    context_hint: str = "", corrections: dict[str, str] | None = None, image_path: Path | None = None,
    state_dir: Path | None = None,
) -> TranscriptResult:
    if provider_override:
        return transcribe_with_provider(provider_override, audio_path, glossary, cfg, model_override=model_override, config_dir=config_dir, context_hint=context_hint, corrections=corrections, image_path=image_path, state_dir=state_dir)
    errors: list[str] = []
    for prov in cfg.get("provider_chain", ["gemini", "nvidia-whisper", "local-whisper"]):
        try:
            return transcribe_with_provider(prov, audio_path, glossary, cfg, config_dir=config_dir, context_hint=context_hint, corrections=corrections, image_path=image_path, state_dir=state_dir)
        except Exception as exc:
            errors.append(f"{prov}: {exc}")
    raise TranscriptionError("All providers failed -> " + " | ".join(errors))
