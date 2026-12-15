"""Multi-provider speech transcription adapters (Gemini REST, NVIDIA NIM, OpenAI Whisper, Local Whisper)."""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import difflib
import json
import re
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Iterator

import httpx

from voice_dictation.config import apply_corrections, resolve_api_key

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

AUDIO_MIME_TYPES = {
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
    ".aac": "audio/aac",
}


def detect_audio_mime(audio_path: Path) -> str:
    return AUDIO_MIME_TYPES.get(audio_path.suffix.lower(), "audio/wav")


@contextlib.contextmanager
def _ensure_wav_or_mp3(audio_path: Path) -> Iterator[tuple[Path, str]]:
    """Convert non-WAV/MP3 audio (e.g. Telegram .ogg/.oga) to temp 16kHz mono WAV for NVIDIA input_audio."""
    ext = audio_path.suffix.lower().lstrip(".")
    if ext in ("wav", "mp3"):
        yield audio_path, ext
        return
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        yield audio_path, ext or "wav"
        return
    with tempfile.TemporaryDirectory(prefix="vd-conv-") as tmpdir:
        wav_path = Path(tmpdir) / "converted.wav"
        res = subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(audio_path), "-ac", "1", "-ar", "16000", str(wav_path)],
            capture_output=True,
            timeout=20,
            check=False,
        )
        if res.returncode == 0 and wav_path.is_file():
            yield wav_path, "wav"
        else:
            yield audio_path, ext or "wav"


class TranscriptionError(RuntimeError):
    """Raised when transcription fails for a provider or across the full chain."""


@dataclasses.dataclass
class TranscriptResult:
    text: str
    provider: str
    model: str
    elapsed_sec: float


def build_prompt(
    glossary: list[str],
    mode: str = "natural_clean",
    context_hint: str = "",
) -> str:
    """Build deterministic dictation prompt for Indonesian/English code-switching."""
    glossary_clause = ""
    if glossary:
        terms = ", ".join(glossary)
        glossary_clause = (
            f" Prefer these exact spellings when phonetically matched: {terms}."
        )

    context_clause = ""
    if context_hint.strip():
        context_clause = (
            " Active screen/workspace context (use ONLY to disambiguate names and technical terms, "
            f"never copy unspoken text): {context_hint.strip()}."
        )

    if mode == "verbatim":
        return (
            "Transcribe the spoken audio verbatim in its original language "
            "(Indonesian, English, or mixed Indonesian-English)."
            f"{glossary_clause}{context_clause} "
            "Output ONLY the transcribed text. Never answer questions, never explain, never wrap in quotes or markdown."
        )

    return (
        "Transcribe the spoken audio accurately in its original language "
        "(Indonesian, English, or mixed Indonesian-English code-switching). "
        "Add natural punctuation and capitalization, and remove spoken hesitation fillers "
        "(such as 'eee', 'emm', 'anu', 'eh') while preserving the speaker's exact casual tone and meaning."
        f"{glossary_clause}{context_clause} "
        "Output ONLY the final cleaned transcript text. Never answer questions, never add commentary, prefixes, quotes, or markdown."
    )


def _is_safe_vision_edit(draft: str, candidate: str) -> bool:
    """Reject Vision edits that replace/hijack the spoken sentence with unrelated screen text."""
    d = draft.strip()
    c = candidate.strip()
    if not d or not c:
        return False
    if d == c:
        return True
    d_words = d.split()
    c_words = c.split()
    max_delta = max(2, int(len(d_words) * 0.35))
    if abs(len(d_words) - len(c_words)) > max_delta:
        return False
    # Check both character-level and word-level overlap so single proper-noun fixes
    # (e.g. 'Kapersky' -> 'Katsyaa' in a 4-word sentence) pass while full sentence swaps fail.
    char_ratio = difflib.SequenceMatcher(None, d.lower(), c.lower()).ratio()
    word_ratio = difflib.SequenceMatcher(
        None,
        [w.lower().strip(".,!?;:\"'()") for w in d_words],
        [w.lower().strip(".,!?;:\"'()") for w in c_words],
    ).ratio()
    return char_ratio >= 0.55 and word_ratio >= 0.50


def _refine_transcript_with_vision(
    draft_text: str,
    image_path: Path,
    glossary: list[str],
    cfg: dict[str, Any],
    *,
    config_dir: Path | None = None,
) -> tuple[str, float]:
    """Use Gemini Vision strictly to fix proper-noun/term spellings visible in the active window.

    Degrades gracefully to draft_text on API failure or unsafe rewrite.
    """
    if not draft_text.strip() or not image_path.is_file():
        return draft_text, 0.0
    api_key = resolve_api_key("gemini", config_dir=config_dir)
    if not api_key:
        return draft_text, 0.0

    vcfg = cfg.get("vision", {})
    model = vcfg.get("model", "gemini-3.5-flash-lite")
    timeout = float(vcfg.get("timeout_sec", 20))
    glossary_line = f"Known glossary terms: {', '.join(glossary)}.\n" if glossary else ""
    prompt = (
        "You are a strict proper-noun spelling corrector for speech-to-text.\n"
        f"{glossary_line}"
        "Compare DRAFT_TRANSCRIPT against visible names, mascots, filenames, UI identifiers, "
        "and technical terms in the attached screenshot:\n"
        "1. ONLY fix phonetic misspellings of proper nouns or technical terms that are ALREADY spoken "
        "in DRAFT_TRANSCRIPT and visibly spelled in the screenshot (e.g. 'Kapersky' -> 'Katsyaa').\n"
        "2. NEVER copy unrelated sentences, chat bubbles, headings, or text from the screenshot.\n"
        "3. NEVER translate, answer, summarize, add, or drop words/clauses.\n"
        "4. If no proper noun in DRAFT_TRANSCRIPT needs spelling correction, return DRAFT_TRANSCRIPT verbatim.\n"
        "5. Output ONLY the final transcript text, nothing else.\n\n"
        f"DRAFT_TRANSCRIPT:\n{draft_text}"
    )

    img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    url = f"{GEMINI_API_BASE}/models/{model}:generateContent"
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                    {"text": prompt},
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 512,
        },
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    t0 = time.monotonic()
    try:
        resp = _post_with_retry(url, headers=headers, json_body=payload, timeout=timeout)
        elapsed = time.monotonic() - t0
        if resp.status_code != 200:
            return draft_text, elapsed
        body = resp.json()
        parts: list[str] = []
        for cand in body.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                if part.get("text"):
                    parts.append(part["text"])
        candidate = _clean_output(" ".join(parts))
    except Exception:
        return draft_text, time.monotonic() - t0

    if candidate and _is_safe_vision_edit(draft_text, candidate):
        return candidate, elapsed
    return draft_text, elapsed


_WHISPER_HALLUCINATIONS: set[str] = {
    "terima kasih telah menonton",
    "terima kasih sudah menonton",
    "terima kasih telah menyaksikan",
    "terima kasih sudah menyaksikan",
    "terima kasih telah menonton video ini",
    "terima kasih banyak telah menonton",
    "terima kasih",
    "sampai jumpa di video selanjutnya",
    "jangan lupa subscribe",
    "jangan lupa like dan subscribe",
    "selamat menikmati",
    "thank you for watching",
    "thanks for watching",
    "thanks for watching!",
    "thank you for watching this video",
    "please subscribe",
    "like and subscribe",
    "subtitles by the amara org community",
    "amara org",
}


def is_whisper_hallucination(text: str) -> bool:
    """Return True if Whisper output is purely a known YouTube-subtitle silence hallucination."""
    norm = re.sub(r"[^\w\s]", " ", text.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm in _WHISPER_HALLUCINATIONS


def _clean_output(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            cleaned = "\n".join(lines[1:-1]).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _post_with_retry(
    url: str,
    *,
    headers: dict[str, str],
    timeout: float,
    json_body: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            if files is not None:
                resp = httpx.post(url, headers=headers, data=data, files=files, timeout=timeout)
            else:
                resp = httpx.post(url, headers=headers, json=json_body, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                time.sleep(0.4)
                continue
            return resp
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.4)
                continue
            raise TranscriptionError(f"Network error: {exc}") from exc
    raise TranscriptionError(f"Request failed: {last_exc}")


def _call_gemini_model(
    model: str,
    *,
    api_key: str,
    audio_b64: str,
    mime_type: str,
    prompt: str,
    timeout: float,
) -> TranscriptResult:
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    t0 = time.monotonic()

    if "transcribe" in model:
        url = f"{GEMINI_API_BASE}/interactions"
        payload = {
            "model": model,
            "stream": False,
            "store": False,
            "input": [
                {"type": "audio", "mime_type": mime_type, "data": audio_b64},
                {"type": "text", "text": prompt},
            ],
        }
        resp = _post_with_retry(url, headers=headers, json_body=payload, timeout=timeout)
        elapsed = time.monotonic() - t0
        if resp.status_code != 200:
            raise TranscriptionError(f"Gemini interactions HTTP {resp.status_code}: {resp.text[:200]}")
        body = resp.json()
        parts: list[str] = []
        for step in body.get("steps", []):
            for item in step.get("content", []):
                if item.get("type") == "text" and item.get("text"):
                    parts.append(item["text"])
        if not parts:
            for out in body.get("outputs", []):
                if out.get("text"):
                    parts.append(out["text"])
        text = _clean_output(" ".join(parts))
    else:
        url = f"{GEMINI_API_BASE}/models/{model}:generateContent"
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inline_data": {"mime_type": mime_type, "data": audio_b64}},
                        {"text": prompt},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": 1024,
            },
        }
        resp = _post_with_retry(url, headers=headers, json_body=payload, timeout=timeout)
        elapsed = time.monotonic() - t0
        if resp.status_code != 200:
            raise TranscriptionError(f"Gemini generateContent HTTP {resp.status_code}: {resp.text[:200]}")
        body = resp.json()
        parts = []
        for cand in body.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                if part.get("text"):
                    parts.append(part["text"])
        text = _clean_output(" ".join(parts))

    if not text:
        raise TranscriptionError(f"Gemini ({model}) returned empty transcript")
    return TranscriptResult(text=text, provider="gemini", model=model, elapsed_sec=elapsed)


def _transcribe_gemini(
    audio_path: Path,
    glossary: list[str],
    cfg: dict[str, Any],
    model_override: str | None = None,
    config_dir: Path | None = None,
    context_hint: str = "",
) -> TranscriptResult:
    api_key = resolve_api_key("gemini", config_dir=config_dir)
    if not api_key:
        raise TranscriptionError("GEMINI_API_KEY not found in env, .env, or keyring")

    gcfg = cfg["gemini"]
    model = model_override or gcfg["model"]
    timeout = float(gcfg.get("timeout_sec", 45))
    mode = gcfg.get("mode", "natural_clean")
    prompt = build_prompt(glossary, mode=mode, context_hint=context_hint)
    audio_b64 = base64.b64encode(audio_path.read_bytes()).decode("ascii")
    mime_type = detect_audio_mime(audio_path)

    try:
        return _call_gemini_model(
            model,
            api_key=api_key,
            audio_b64=audio_b64,
            mime_type=mime_type,
            prompt=prompt,
            timeout=timeout,
        )
    except TranscriptionError as primary_exc:
        fallback_model = gcfg.get("transcribe_model")
        if model_override is not None or not fallback_model or fallback_model == model:
            raise
        try:
            return _call_gemini_model(
                fallback_model,
                api_key=api_key,
                audio_b64=audio_b64,
                mime_type=mime_type,
                prompt=prompt,
                timeout=timeout,
            )
        except Exception as fallback_exc:
            raise TranscriptionError(f"{primary_exc} | fallback {fallback_model}: {fallback_exc}") from fallback_exc


def _transcribe_nvidia(
    audio_path: Path,
    glossary: list[str],
    cfg: dict[str, Any],
    model_override: str | None = None,
    config_dir: Path | None = None,
    context_hint: str = "",
) -> TranscriptResult:
    api_key = resolve_api_key("nvidia", config_dir=config_dir)
    if not api_key:
        raise TranscriptionError("NVIDIA_API_KEY not found in env, .env, or ~/.hermes/.env")

    ncfg = cfg["nvidia"]
    base_url = ncfg.get("base_url", "https://integrate.api.nvidia.com/v1").rstrip("/")
    model = model_override or ncfg["model"]
    timeout = float(ncfg.get("timeout_sec", 25))
    enable_thinking = bool(ncfg.get("enable_thinking", False))
    prompt = build_prompt(
        glossary,
        mode=cfg["gemini"].get("mode", "natural_clean"),
        context_hint=context_hint,
    )

    with _ensure_wav_or_mp3(audio_path) as (ready_path, fmt):
        audio_b64 = base64.b64encode(ready_path.read_bytes()).decode("ascii")

        payload = {
            "model": model,
            "max_tokens": 512,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "input_audio", "input_audio": {"data": audio_b64, "format": fmt}},
                    ],
                }
            ],
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        t0 = time.monotonic()
        resp = _post_with_retry(f"{base_url}/chat/completions", headers=headers, json_body=payload, timeout=timeout)
        elapsed = time.monotonic() - t0
    if resp.status_code != 200:
        raise TranscriptionError(f"NVIDIA NIM HTTP {resp.status_code}: {resp.text[:200]}")

    body = resp.json()
    content = ""
    choices = body.get("choices", [])
    if choices:
        content = choices[0].get("message", {}).get("content") or ""
    text = _clean_output(content)
    if not text:
        raise TranscriptionError(f"NVIDIA NIM ({model}) returned empty transcript")
    return TranscriptResult(text=text, provider="nvidia", model=model, elapsed_sec=elapsed)


@contextlib.contextmanager
def _ensure_pcm_wav(audio_path: Path) -> Iterator[Path]:
    """Ensure audio is 16kHz mono PCM WAV for NVIDIA Riva gRPC Whisper."""
    if audio_path.suffix.lower() == ".wav":
        yield audio_path
        return
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise TranscriptionError("ffmpeg required to convert non-WAV audio for nvidia-whisper")
    with tempfile.TemporaryDirectory(prefix="vd-riva-") as tmpdir:
        wav_path = Path(tmpdir) / "converted.wav"
        res = subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(audio_path), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav_path)],
            capture_output=True,
            timeout=20,
            check=False,
        )
        if res.returncode != 0 or not wav_path.is_file():
            raise TranscriptionError(f"ffmpeg conversion failed for nvidia-whisper: {res.stderr.decode(errors='ignore')[:160]}")
        yield wav_path


def _pb_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_field_varint(num: int, val: int) -> bytes:
    return _pb_varint((num << 3) | 0) + _pb_varint(val)


def _pb_field_bytes(num: int, val: bytes) -> bytes:
    return _pb_varint((num << 3) | 2) + _pb_varint(len(val)) + val


def _encode_riva_recognize_request(pcm: bytes, *, sample_rate: int, channels: int, language: str) -> bytes:
    """Encode nvidia.riva.asr.RecognizeRequest wire bytes without external riva stubs."""
    cfg_bytes = (
        _pb_field_varint(1, 1)  # LINEAR_PCM
        + _pb_field_varint(2, sample_rate)
        + _pb_field_bytes(3, language.encode("utf-8"))
        + _pb_field_varint(4, 1)  # max_alternatives
        + _pb_field_varint(6, 1)  # enable_automatic_punctuation
        + _pb_field_varint(8, channels)
    )
    return _pb_field_bytes(1, cfg_bytes) + _pb_field_bytes(2, pcm)


def _decode_riva_recognize_response(buf: bytes) -> str:
    """Decode transcript strings from nvidia.riva.asr.RecognizeResponse wire bytes."""
    def read_varint(data: bytes, idx: int) -> tuple[int, int]:
        val = shift = 0
        while idx < len(data):
            byte = data[idx]
            idx += 1
            val |= (byte & 0x7F) << shift
            if not (byte & 0x80):
                break
            shift += 7
        return val, idx

    def iter_fields(data: bytes):
        idx = 0
        while idx < len(data):
            tag, idx = read_varint(data, idx)
            fnum, wt = tag >> 3, tag & 7
            if wt == 0:
                val, idx = read_varint(data, idx)
                yield fnum, wt, val
            elif wt == 2:
                ln, idx = read_varint(data, idx)
                yield fnum, wt, data[idx : idx + ln]
                idx += ln
            elif wt == 5:
                yield fnum, wt, data[idx : idx + 4]
                idx += 4
            elif wt == 1:
                yield fnum, wt, data[idx : idx + 8]
                idx += 8
            else:
                break

    transcripts: list[str] = []
    for f1, wt1, v1 in iter_fields(buf):
        if f1 == 1 and wt1 == 2:
            for f2, wt2, v2 in iter_fields(v1):
                if f2 == 1 and wt2 == 2:
                    for f3, wt3, v3 in iter_fields(v2):
                        if f3 == 1 and wt3 == 2:
                            text = v3.decode("utf-8", errors="replace").strip()
                            if text:
                                transcripts.append(text)
                            break
                    break
    return " ".join(transcripts).strip()


def _transcribe_nvidia_whisper(
    audio_path: Path,
    glossary: list[str],
    cfg: dict[str, Any],
    model_override: str | None = None,
    config_dir: Path | None = None,
) -> TranscriptResult:
    try:
        import grpc
    except ImportError as exc:
        raise TranscriptionError("grpc package is required for nvidia-whisper") from exc

    api_key = resolve_api_key("nvidia-whisper", config_dir=config_dir)
    if not api_key:
        raise TranscriptionError("NVIDIA_API_KEY not found in env, .env, or ~/.hermes/.env")

    nwcfg = cfg.get("nvidia_whisper", {})
    target = nwcfg.get("grpc_target", "grpc.nvcf.nvidia.com:443")
    function_id = model_override or nwcfg.get("function_id", "b702f636-f60c-4a3d-a6f4-f3568c13bd7d")
    language = nwcfg.get("language", "id")
    timeout = float(nwcfg.get("timeout_sec", 30))

    with _ensure_pcm_wav(audio_path) as wav_path:
        with wave.open(str(wav_path), "rb") as wf:
            sample_rate = wf.getframerate()
            channels = wf.getnchannels()
            pcm = wf.readframes(wf.getnframes())

    req_bytes = _encode_riva_recognize_request(
        pcm,
        sample_rate=sample_rate,
        channels=channels,
        language=language,
    )
    metadata = [
        ("function-id", function_id),
        ("authorization", f"Bearer {api_key}"),
    ]

    t0 = time.monotonic()
    with grpc.secure_channel(target, grpc.ssl_channel_credentials()) as chan:
        call = chan.unary_unary(
            "/nvidia.riva.asr.RivaSpeechRecognition/Recognize",
            request_serializer=lambda x: x,
            response_deserializer=lambda x: x,
        )
        try:
            resp_bytes = call(req_bytes, metadata=metadata, timeout=timeout)
        except grpc.RpcError as exc:
            raise TranscriptionError(f"NVIDIA NIM Whisper gRPC {exc.code()}: {exc.details()}") from exc
    elapsed = time.monotonic() - t0

    text = _clean_output(_decode_riva_recognize_response(resp_bytes))
    if not text:
        raise TranscriptionError("NVIDIA NIM Whisper returned empty transcript")
    if is_whisper_hallucination(text):
        raise TranscriptionError(f"NVIDIA NIM Whisper hallucination filtered: {text!r}")
    return TranscriptResult(
        text=text,
        provider="nvidia-whisper",
        model=f"openai/whisper-large-v3 ({language})",
        elapsed_sec=elapsed,
    )


def _transcribe_openai_whisper(
    audio_path: Path,
    glossary: list[str],
    cfg: dict[str, Any],
    model_override: str | None = None,
    config_dir: Path | None = None,
) -> TranscriptResult:
    wcfg = cfg.get("openai_whisper", {})
    base_url = (wcfg.get("base_url") or "").rstrip("/")
    if not base_url:
        raise TranscriptionError("openai_whisper.base_url is not configured")
    api_key = resolve_api_key("openai-whisper", config_dir=config_dir)
    if not api_key:
        raise TranscriptionError("OPENAI_WHISPER_API_KEY not configured")

    model = model_override or wcfg.get("model", "whisper-large-v3-turbo")
    timeout = float(wcfg.get("timeout_sec", 20))
    form_data: dict[str, str] = {"model": model, "response_format": "json"}
    if wcfg.get("language"):
        form_data["language"] = str(wcfg["language"])
    if glossary:
        form_data["prompt"] = ", ".join(glossary)

    headers = {"Authorization": f"Bearer {api_key}"}
    t0 = time.monotonic()
    with open(audio_path, "rb") as fh:
        resp = _post_with_retry(
            f"{base_url}/audio/transcriptions",
            headers=headers,
            data=form_data,
            files={"file": (audio_path.name, fh, "audio/wav")},
            timeout=timeout,
        )
    elapsed = time.monotonic() - t0
    if resp.status_code != 200:
        raise TranscriptionError(f"OpenAI Whisper HTTP {resp.status_code}: {resp.text[:200]}")
    text = _clean_output(resp.json().get("text", ""))
    if not text:
        raise TranscriptionError(f"OpenAI Whisper ({model}) returned empty transcript")
    if is_whisper_hallucination(text):
        raise TranscriptionError(f"OpenAI Whisper hallucination filtered: {text!r}")
    return TranscriptResult(text=text, provider="openai-whisper", model=model, elapsed_sec=elapsed)


_LOCAL_WHISPER_SCRIPT = r"""
import json, sys
from faster_whisper import WhisperModel
model_dir, audio_path, compute_type, threads, initial_prompt = sys.argv[1:6]
model = WhisperModel(model_dir, device="cpu", compute_type=compute_type, cpu_threads=int(threads))
kwargs = {"beam_size": 1, "vad_filter": True}
if initial_prompt:
    kwargs["initial_prompt"] = initial_prompt
segs, _ = model.transcribe(audio_path, **kwargs)
print(json.dumps({"text": " ".join(s.text.strip() for s in segs).strip()}))
"""


def _transcribe_local_whisper(
    audio_path: Path,
    glossary: list[str],
    cfg: dict[str, Any],
    model_override: str | None = None,
    config_dir: Path | None = None,
) -> TranscriptResult:
    lcfg = cfg["local_whisper"]
    python_bin = Path(lcfg["python_bin"])
    model_dir = Path(model_override or lcfg["model_dir"])
    if not python_bin.is_file():
        raise TranscriptionError(f"Local whisper python not found: {python_bin}")
    if not model_dir.is_dir():
        raise TranscriptionError(f"Local whisper model dir not found: {model_dir}")

    timeout = float(lcfg.get("timeout_sec", 60))
    initial_prompt = ", ".join(glossary) if glossary else ""
    t0 = time.monotonic()
    res = subprocess.run(
        [
            str(python_bin),
            "-c",
            _LOCAL_WHISPER_SCRIPT,
            str(model_dir),
            str(audio_path),
            str(lcfg.get("compute_type", "int8")),
            str(lcfg.get("cpu_threads", 4)),
            initial_prompt,
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    elapsed = time.monotonic() - t0
    if res.returncode != 0:
        raise TranscriptionError(f"Local whisper failed: {res.stderr.strip()[:200]}")
    try:
        text = _clean_output(json.loads(res.stdout.strip().splitlines()[-1]).get("text", ""))
    except Exception as exc:
        raise TranscriptionError(f"Local whisper parse error: {exc}") from exc
    if not text:
        raise TranscriptionError("Local whisper returned empty transcript")
    if is_whisper_hallucination(text):
        raise TranscriptionError(f"Local whisper hallucination filtered: {text!r}")
    return TranscriptResult(
        text=text,
        provider="local-whisper",
        model=model_dir.name,
        elapsed_sec=elapsed,
    )


def transcribe_with_provider(
    provider: str,
    audio_path: Path,
    glossary: list[str],
    cfg: dict[str, Any],
    model_override: str | None = None,
    config_dir: Path | None = None,
    context_hint: str = "",
    corrections: dict[str, str] | None = None,
    image_path: Path | None = None,
) -> TranscriptResult:
    """Transcribe audio with one explicitly selected provider."""
    adapters = {
        "gemini": _transcribe_gemini,
        "nvidia-whisper": _transcribe_nvidia_whisper,
        "nvidia": _transcribe_nvidia,
        "openai-whisper": _transcribe_openai_whisper,
        "local-whisper": _transcribe_local_whisper,
    }
    adapter = adapters.get(provider)
    if adapter is None:
        raise TranscriptionError(f"Unknown provider: {provider}")
    kwargs: dict[str, Any] = {
        "model_override": model_override,
        "config_dir": config_dir,
    }
    if provider in ("gemini", "nvidia") and context_hint:
        kwargs["context_hint"] = context_hint
    result = adapter(audio_path, glossary, cfg, **kwargs)
    if image_path is not None and image_path.is_file():
        refined_text, vision_sec = _refine_transcript_with_vision(
            result.text,
            image_path,
            glossary,
            cfg,
            config_dir=config_dir,
        )
        result = dataclasses.replace(
            result,
            text=refined_text,
            elapsed_sec=result.elapsed_sec + vision_sec,
        )
    if corrections:
        result = dataclasses.replace(result, text=apply_corrections(result.text, corrections))
    return result


def transcribe_audio(
    audio_path: Path,
    glossary: list[str],
    cfg: dict[str, Any],
    provider_override: str | None = None,
    model_override: str | None = None,
    config_dir: Path | None = None,
    context_hint: str = "",
    corrections: dict[str, str] | None = None,
    image_path: Path | None = None,
) -> TranscriptResult:
    """Transcribe audio using provider_override or walking cfg['provider_chain'] with auto-fallback."""
    if provider_override:
        return transcribe_with_provider(
            provider_override,
            audio_path,
            glossary,
            cfg,
            model_override=model_override,
            config_dir=config_dir,
            context_hint=context_hint,
            corrections=corrections,
            image_path=image_path,
        )

    errors: list[str] = []
    for provider in cfg.get("provider_chain", ["gemini", "nvidia-whisper", "local-whisper"]):
        try:
            return transcribe_with_provider(
                provider,
                audio_path,
                glossary,
                cfg,
                config_dir=config_dir,
                context_hint=context_hint,
                corrections=corrections,
                image_path=image_path,
            )
        except Exception as exc:
            errors.append(f"{provider}: {exc}")

    raise TranscriptionError("All providers failed -> " + " | ".join(errors))
