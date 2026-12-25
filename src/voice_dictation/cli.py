"""CLI entrypoint for voice-dictate (toggle, retry, test-file, benchmark, add, fix, context, history, learn, doctor)."""

from __future__ import annotations

import argparse, json, shutil, sys, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from voice_dictation.config import CORE_GLOSSARY, DEFAULT_CONFIG_DIR, DEFAULT_STATE_DIR, add_glossary_term, load_config, load_corrections, load_glossary, resolve_api_key, save_correction, sync_defaults
from voice_dictation.context import DictationContext, gather_context
from voice_dictation.injector import copy_to_clipboard, inject_text, notify, play_cue
from voice_dictation.learner import LearnSuggestions, analyze_history, apply_suggestions, read_history
from voice_dictation.recorder import DEFAULT_LAST_AUDIO_PATH, RecorderError, RecordingTooShortError, is_recording, read_state, start_recording, stop_recording, toggle_lock
from voice_dictation.transcriber import TranscriptResult, TranscriptionError, read_model_cooldowns, transcribe_audio, transcribe_with_provider
from voice_dictation.vision import DEFAULT_SENSITIVE_PATTERNS, VisionCaptureResult, capture_active_window_jpeg


def append_history(result: TranscriptResult, *, duration_sec: float | None = None, state_dir: Path = DEFAULT_STATE_DIR, app_class: str = "", window_title: str = "", vision_used: bool = False) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    rec: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "provider": result.provider, "model": result.model,
        "elapsed_sec": round(result.elapsed_sec, 3), "audio_duration_sec": round(duration_sec, 2) if duration_sec is not None else None, "text": result.text,
        **({"app_class": app_class} if app_class else {}), **({"window_title": window_title} if window_title else {}),
        **({"vision_used": True} if vision_used else {}), **({"cleanup_used": True} if result.cleanup_used else {}),
        **({"cleanup_changed": result.cleanup_changed} if result.cleanup_used else {}),
        **({"asr_sec": round(result.asr_sec, 3)} if result.asr_sec > 0 else {}),
        **({"cleanup_sec": round(result.cleanup_sec, 3)} if result.cleanup_sec > 0 else {}),
        **({"fallback_reason": result.fallback_reason} if result.fallback_reason else {}),
        **({"raw_text": result.raw_text} if result.raw_text and result.raw_text != result.text else {}),
    }
    with open(state_dir / "history.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _capture_vision_if_requested(cfg: dict[str, Any], ctx: DictationContext, *, enabled: bool) -> VisionCaptureResult:
    vcfg = cfg.get("vision", {})
    if not enabled or not vcfg.get("enabled", True):
        return VisionCaptureResult(image_path=None, skipped_reason="disabled")
    extra = [str(p) for p in vcfg.get("extra_sensitive_patterns", []) if str(p).strip()]
    return capture_active_window_jpeg(app_class=ctx.app_class, window_title=ctx.window_title, max_width=int(vcfg.get("max_width", 1024)), jpeg_quality=int(vcfg.get("jpeg_quality", 6)), sensitive_patterns=[*DEFAULT_SENSITIVE_PATTERNS, *extra])


def _deliver_result(result: TranscriptResult, cfg: dict[str, Any], duration_sec: float | None, state_dir: Path, *, vision_used: bool = False, ctx: DictationContext | None = None) -> None:
    icfg = cfg["injector"]
    append_history(result, duration_sec=duration_sec, state_dir=state_dir, app_class=ctx.app_class if ctx else "", window_title=ctx.window_title if ctx else "", vision_used=vision_used)
    pasted = inject_text(result.text, auto_paste=bool(icfg.get("auto_paste", True)), restore_clipboard=bool(icfg.get("restore_clipboard", False)), paste_delay_ms=int(icfg.get("paste_delay_ms", 80)))
    play_cue("done", enabled=bool(icfg.get("sound_feedback", True)))
    preview = result.text[:90] + ("..." if len(result.text) > 90 else "")
    tag, n_on = ("Vision · " if vision_used else ""), bool(icfg.get("notify", True))
    if pasted:
        notify(f"Dictation selesai ({tag}{result.elapsed_sec:.1f}s · {result.provider})", preview, enabled=n_on)
    else:
        notify(f"Dictation siap ({tag}{result.elapsed_sec:.1f}s · {result.provider})", "Disalin ke clipboard (tekan Ctrl+V)" if copy_to_clipboard(result.text) else preview, enabled=n_on)


def _select_prompt_terms(static_glossary: list[str], ctx: DictationContext, *, max_terms: int = 28) -> list[str]:
    """Keep ASR prompt compact and high-signal: active window -> core glossary -> ambient -> remaining static."""
    if max_terms <= 0:
        return []
    static_map = {t.lower(): t for t in static_glossary}
    core = [static_map.get(t.lower(), t) for t in CORE_GLOSSARY if t.lower() in static_map]
    seen: set[str] = set()
    out: list[str] = []
    for raw in (*ctx.window_terms, *core, *ctx.dynamic_terms, *static_glossary):
        if (t := raw.strip()) and (k := t.lower()) not in seen:
            seen.add(k)
            out.append(t)
            if len(out) >= max_terms:
                break
    return out


def _prepare_vocabulary(cfg: dict[str, Any], *, config_dir: Path, state_dir: Path, include_window: bool) -> tuple[list[str], str, dict[str, str], DictationContext]:
    glossary, corrs = load_glossary(config_dir=config_dir), load_corrections(config_dir=config_dir)
    ctx = gather_context(cfg, glossary, exclude_terms=corrs.keys(), include_window=include_window, state_dir=state_dir)
    max_terms = int(cfg.get("context", {}).get("max_prompt_terms", 28))
    return _select_prompt_terms(glossary, ctx, max_terms=max_terms), ctx.prompt_hint(), corrs, ctx


def _run_transcription(audio_path: Path, cfg: dict[str, Any], *, config_dir: Path, state_dir: Path, include_window: bool, vision: bool, provider: str | None = None, model: str | None = None, on_vision_ready: Any = None) -> tuple[TranscriptResult, DictationContext, VisionCaptureResult]:
    glossary, hint, corrs, ctx = _prepare_vocabulary(cfg, config_dir=config_dir, state_dir=state_dir, include_window=include_window)
    vcap = _capture_vision_if_requested(cfg, ctx, enabled=vision)
    if on_vision_ready:
        on_vision_ready(vcap)
    try:
        res = transcribe_audio(audio_path, glossary, cfg, provider_override=provider, model_override=model, config_dir=config_dir, context_hint=hint, corrections=corrs, image_path=vcap.image_path, state_dir=state_dir)
    finally:
        vcap.cleanup()
    return res, ctx, vcap


def cmd_toggle(*, config_dir: Path = DEFAULT_CONFIG_DIR, state_dir: Path = DEFAULT_STATE_DIR, provider_override: str | None = None, vision: bool = False) -> int:
    cfg = load_config(config_dir=config_dir)
    icfg, rcfg = cfg["injector"], cfg["recorder"]
    notify_on, sound_on = bool(icfg.get("notify", True)), bool(icfg.get("sound_feedback", True))
    try:
        with toggle_lock():
            if not is_recording():
                start_recording(sample_rate=int(rcfg.get("sample_rate", 16000)), channels=int(rcfg.get("channels", 1)), max_duration_sec=int(rcfg.get("max_duration_sec", 300)), vision=vision)
                play_cue("start", enabled=sound_on)
                notify("Merekam suara (Vision)..." if vision else "Merekam suara...", "Tekan shortcut lagi untuk selesai.", enabled=notify_on, timeout_ms=4000)
                return 0
            prev = read_state()
            use_vision = bool(vision or (prev and prev.vision))
            audio_path, duration = stop_recording(min_duration_sec=float(rcfg.get("min_duration_sec", 0.4)))
    except RecordingTooShortError:
        notify("Rekaman terlalu singkat", "Dibatalkan (tidak mengirim ke API).", enabled=notify_on)
        return 0
    except RecorderError as exc:
        play_cue("error", enabled=sound_on)
        notify("Error rekam audio", str(exc), enabled=notify_on)
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    def _on_v(vcap: VisionCaptureResult) -> None:
        if vcap.image_path is not None:
            notify("Memproses transkrip (Vision)...", f"Durasi {duration:.1f}s", enabled=notify_on, timeout_ms=10000)
        elif use_vision and vcap.skipped_reason.startswith("sensitive:"):
            notify("Memproses transkrip (audio saja)...", f"Durasi {duration:.1f}s · Vision dilewati (window sensitif)", enabled=notify_on, timeout_ms=10000)
        else:
            notify("Memproses transkrip...", f"Durasi {duration:.1f}s", enabled=notify_on, timeout_ms=10000)

    try:
        res, ctx, vcap = _run_transcription(audio_path, cfg, config_dir=config_dir, state_dir=state_dir, include_window=True, vision=use_vision, provider=provider_override, on_vision_ready=_on_v)
    except TranscriptionError as exc:
        play_cue("error", enabled=sound_on)
        notify("Transkripsi gagal", "Audio disimpan. Jalankan: voice-dictate retry", enabled=notify_on, timeout_ms=4000)
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    _deliver_result(res, cfg, duration, state_dir, vision_used=vcap.image_path is not None, ctx=ctx)
    print(res.text)
    return 0


def cmd_retry(*, config_dir: Path = DEFAULT_CONFIG_DIR, state_dir: Path = DEFAULT_STATE_DIR, provider_override: str | None = None, vision: bool = False, last_audio_path: Path = DEFAULT_LAST_AUDIO_PATH) -> int:
    if not last_audio_path.is_file():
        print(f"Tidak ada file audio terakhir di {last_audio_path}", file=sys.stderr)
        return 1
    cfg = load_config(config_dir=config_dir)
    try:
        res, ctx, vcap = _run_transcription(last_audio_path, cfg, config_dir=config_dir, state_dir=state_dir, include_window=True, vision=vision, provider=provider_override)
    except TranscriptionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    _deliver_result(res, cfg, None, state_dir, vision_used=vcap.image_path is not None, ctx=ctx)
    print(res.text)
    return 0


def cmd_test_file(audio_path: Path, *, provider: str | None = None, model: str | None = None, raw: bool = False, with_context: bool = False, vision: bool = False, config_dir: Path = DEFAULT_CONFIG_DIR, state_dir: Path = DEFAULT_STATE_DIR) -> int:
    if not audio_path.is_file():
        print(f"File tidak ditemukan: {audio_path}", file=sys.stderr)
        return 1
    res, _, vcap = _run_transcription(audio_path, load_config(config_dir=config_dir), config_dir=config_dir, state_dir=state_dir, include_window=(with_context or vision), vision=vision, provider=provider, model=model)
    if not raw:
        vtag = f" +vision({vcap.size_bytes // 1024}KB)" if vcap.image_path else ""
        print(f"[{res.provider} / {res.model}{vtag}] {res.elapsed_sec:.2f}s")
    print(res.text)
    return 0


def cmd_benchmark(audio_path: Path, *, config_dir: Path = DEFAULT_CONFIG_DIR, state_dir: Path = DEFAULT_STATE_DIR) -> int:
    if not audio_path.is_file():
        print(f"File tidak ditemukan: {audio_path}", file=sys.stderr)
        return 1
    cfg = load_config(config_dir=config_dir)
    glossary, hint, corrs, _ = _prepare_vocabulary(cfg, config_dir=config_dir, state_dir=state_dir, include_window=False)
    print(f"Benchmarking: {audio_path}\n" + "-" * 78)
    for prov, model in (("gemini", cfg["gemini"].get("model", "gemini-3.5-transcribe")), ("gemini", cfg["gemini"].get("transcribe_model", "gemini-3.5-flash-lite")), ("nvidia-whisper", None), ("nvidia", cfg["nvidia"].get("model")), ("local-whisper", None)):
        label = f"{prov}:{model or 'faster-whisper-base'}"
        try:
            res = transcribe_with_provider(prov, audio_path, glossary, cfg, model_override=model, config_dir=config_dir, context_hint=hint, corrections=corrs)
            print(f"[PASS] {res.elapsed_sec:5.2f}s | {label}\n       -> {res.text}")
        except Exception as exc:
            print(f"[FAIL] ----- | {label} -> {exc}")
    return 0


def cmd_add(terms: list[str], *, config_dir: Path = DEFAULT_CONFIG_DIR) -> int:
    added, skipped = [], []
    for t in terms:
        (added if add_glossary_term(t, config_dir=config_dir) else skipped).append(t.strip())
    if added:
        print("Added to glossary:", ", ".join(added))
    if skipped:
        print("Already in glossary (skipped):", ", ".join(skipped))
    return 0


def cmd_fix(wrong: str, right: str, *, config_dir: Path = DEFAULT_CONFIG_DIR) -> int:
    try:
        save_correction(wrong, right, config_dir=config_dir)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Saved correction: '{wrong.strip()}' -> '{right.strip()}' (+ added '{right.strip()}' to glossary)")
    return 0


def cmd_context(*, refresh: bool = False, config_dir: Path = DEFAULT_CONFIG_DIR, state_dir: Path = DEFAULT_STATE_DIR) -> int:
    cfg, glossary, corrs = load_config(config_dir=config_dir), load_glossary(config_dir=config_dir), load_corrections(config_dir=config_dir)
    ctx = gather_context(cfg, glossary, exclude_terms=corrs.keys(), include_window=True, state_dir=state_dir, force_refresh=refresh)
    print(f"=== voice-dictate context ===\nCapture time   : {ctx.elapsed_ms:.1f} ms\nActive app     : {ctx.app_class or '(none)'}\nWindow title   : {ctx.window_title or '(none)'}\nWorkspace CWD  : {ctx.cwd_name or '(none)'}\nPrompt hint    : {ctx.prompt_hint() or '(none)'}\nStatic glossary: {len(glossary)} terms\nDynamic terms  : {len(ctx.dynamic_terms)} terms -> {', '.join(ctx.dynamic_terms) if ctx.dynamic_terms else '(none)'}\nCorrections    : {len(corrs)} rules")
    for w, r in corrs.items():
        print(f"  {w} -> {r}")
    return 0


def cmd_history(*, limit: int = 20, state_dir: Path = DEFAULT_STATE_DIR) -> int:
    records = read_history(state_dir=state_dir, limit=limit)
    if not records:
        print("Belum ada histori dikte.")
        return 0
    print(f"=== voice-dictate history (last {len(records)}) ===")
    for i, rec in enumerate(records, 1):
        ts_raw = str(rec.get("timestamp_utc", ""))
        try:
            ts = datetime.fromisoformat(ts_raw).astimezone().strftime("%m-%d %H:%M")
        except Exception:
            ts = ts_raw[:16]
        dur = f"{rec['audio_duration_sec']:.0f}s" if isinstance(rec.get("audio_duration_sec"), (int, float)) else "-"
        el = f"{rec['elapsed_sec']:.1f}s" if isinstance(rec.get("elapsed_sec"), (int, float)) else "-"
        print(f"{i:2d}. [{ts} | {rec.get('provider', '?')} | {dur}->{el}{' [V]' if rec.get('vision_used') else ''}] {rec.get('text', '')}")
    return 0


def cmd_learn(*, limit: int = 50, dry_run: bool = False, apply_all: bool = False, config_dir: Path = DEFAULT_CONFIG_DIR, state_dir: Path = DEFAULT_STATE_DIR) -> int:
    cfg, records = load_config(config_dir=config_dir), read_history(state_dir=state_dir, limit=limit)
    if not records:
        print("Belum ada histori dikte untuk dipelajari.")
        return 0
    try:
        sug = analyze_history(records, cfg, config_dir=config_dir)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"=== voice-dictate learn ({sug.analyzed_count} records · {sug.elapsed_sec:.2f}s) ===\nRingkasan: {sug.summary}")
    if not sug.new_terms and not sug.corrections:
        print("\nTidak ada istilah atau koreksi baru yang perlu ditambahkan — glossary sudah rapi!")
        return 0
    if sug.new_terms:
        print(f"\n-- Saran istilah baru untuk glossary.txt ({len(sug.new_terms)}) --\n" + "\n".join(f"  T{i}. {t}" for i, t in enumerate(sug.new_terms, 1)))
    if sug.corrections:
        print(f"\n-- Saran koreksi otomatis untuk corrections.json ({len(sug.corrections)}) --\n" + "\n".join(f"  C{i}. '{c.wrong}' -> '{c.right}'" + (f" ({c.reason})" if c.reason else "") for i, c in enumerate(sug.corrections, 1)))
    if dry_run:
        print("\n[dry-run] Tidak ada file yang diubah. Jalankan `voice-dictate learn --apply` untuk menerapkan.")
        return 0
    should_apply = apply_all or (sys.stdin.isatty() and input("\nTerapkan semua saran di atas? [y/N]: ").strip().lower() in ("y", "ya", "yes", "a", "all"))
    if not apply_all and not sys.stdin.isatty():
        print("\n[non-interactive] Jalankan `voice-dictate learn --apply` untuk menerapkan saran di atas.")
        return 0
    if not should_apply:
        print("Dibatalkan (tidak ada perubahan).")
        return 0
    added_t, added_c = apply_suggestions(sug, config_dir=config_dir, state_dir=state_dir)
    print(f"\nSelesai! Ditambahkan {len(added_t)} istilah ke glossary.txt dan {len(added_c)} aturan ke corrections.json.")
    return 0


def cmd_sync_defaults(*, config_dir: Path = DEFAULT_CONFIG_DIR) -> int:
    added_t, added_c = sync_defaults(config_dir=config_dir)
    print(f"Synced defaults into {config_dir}: +{len(added_t)} glossary terms, +{len(added_c)} correction rules.")
    if added_t:
        print("  Terms      :", ", ".join(added_t))
    if added_c:
        print("  Corrections:", ", ".join(f"'{w}' -> '{r}'" for w, r in added_c))
    return 0


def cmd_doctor(*, config_dir: Path = DEFAULT_CONFIG_DIR, state_dir: Path = DEFAULT_STATE_DIR) -> int:
    cfg, glossary, corrs = load_config(config_dir=config_dir), load_glossary(config_dir=config_dir), load_corrections(config_dir=config_dir)
    ctx = gather_context(cfg, glossary, exclude_terms=corrs.keys(), include_window=True, state_dir=state_dir)
    vcfg, ccfg, lcfg = cfg.get("vision", {}), cfg.get("cleanup", {}), cfg["local_whisper"]
    vstatus = f"READY ({vcfg.get('model', 'gemini-3.5-flash-lite')}, privacy guard ON)" if vcfg.get("enabled", True) else "OFF"
    cstatus = f"ON ({ccfg.get('model', 'gemini-3.5-flash-lite')}, min_words={ccfg.get('min_words', 24)})" if ccfg.get("enabled", False) else "OFF"
    cds = read_model_cooldowns(state_dir)
    now = time.time()
    cd_line = "\nModel cooldown : " + ", ".join(f"{k} ({int(v - now)}s)" for k, v in cds.items()) if cds else ""
    print(f"=== voice-dictate doctor ===\nConfig dir     : {config_dir}\nProvider chain : {cfg['provider_chain']}\nGlossary terms : {len(glossary)} static + {len(ctx.dynamic_terms)} dynamic ({ctx.elapsed_ms:.1f} ms)\nCorrections    : {len(corrs)} rules\nHistory log    : {len(read_history(state_dir=state_dir, limit=0))} entries\nContext aware  : {'ON' if cfg.get('context', {}).get('enabled', True) else 'OFF'}\nCleanup pass   : {cstatus}\nVision mode    : {vstatus}{cd_line}\n\n-- System binaries --")
    for b in ("ffmpeg", "pw-record", "arecord", "xclip", "xsel", "xdotool", "xprop", "notify-send", "paplay"):
        print(f"  {b:12s}: {f'OK ({p})' if (p := shutil.which(b)) else 'MISSING'}")
    print("\n-- Providers --")
    for prov in ("gemini", "nvidia-whisper", "nvidia", "openai-whisper"):
        print(f"  {prov:14s}: {'KEY OK' if resolve_api_key(prov, config_dir=config_dir) else 'NO KEY'}")
    print(f"  {'local-whisper':14s}: {'READY' if Path(lcfg['python_bin']).is_file() and Path(lcfg['model_dir']).is_dir() else 'MISSING'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voice-dictate", description="Low-latency multi-provider voice dictation")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, h in (("toggle", "Start/stop recording and auto-paste"), ("retry", "Retry last captured audio")):
        p = sub.add_parser(name, help=h); p.add_argument("--provider", default=None); p.add_argument("--vision", action="store_true")
    p_test = sub.add_parser("test-file", help="Transcribe an audio file")
    p_test.add_argument("audio_file", type=Path); p_test.add_argument("--provider", default=None); p_test.add_argument("--model", default=None)
    p_test.add_argument("--raw", action="store_true"); p_test.add_argument("--with-context", action="store_true"); p_test.add_argument("--vision", action="store_true")
    sub.add_parser("benchmark", help="Benchmark all providers").add_argument("audio_file", type=Path)
    sub.add_parser("add", help="Add terms to glossary.txt").add_argument("terms", nargs="+")
    p_fix = sub.add_parser("fix", help="Save wrong -> right correction"); p_fix.add_argument("wrong"); p_fix.add_argument("right")
    sub.add_parser("context", help="Inspect live context").add_argument("--refresh", action="store_true")
    sub.add_parser("history", help="Show dictation history").add_argument("-n", "--limit", type=int, default=20)
    p_learn = sub.add_parser("learn", help="Learn new terms and safe corrections")
    p_learn.add_argument("-n", "--limit", type=int, default=50); p_learn.add_argument("--dry-run", action="store_true"); p_learn.add_argument("--apply", action="store_true")
    sub.add_parser("doctor", help="Check audio tools, X11, context, and providers")
    sub.add_parser("sync-defaults", help="Merge built-in glossary and corrections without overwriting user entries")
    return parser


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    dispatch = {
        "toggle": lambda: cmd_toggle(provider_override=a.provider, vision=a.vision),
        "retry": lambda: cmd_retry(provider_override=a.provider, vision=a.vision),
        "test-file": lambda: cmd_test_file(a.audio_file, provider=a.provider, model=a.model, raw=a.raw, with_context=a.with_context, vision=a.vision),
        "benchmark": lambda: cmd_benchmark(a.audio_file), "add": lambda: cmd_add(a.terms), "fix": lambda: cmd_fix(a.wrong, a.right),
        "context": lambda: cmd_context(refresh=a.refresh), "history": lambda: cmd_history(limit=a.limit),
        "learn": lambda: cmd_learn(limit=a.limit, dry_run=a.dry_run, apply_all=a.apply), "doctor": lambda: cmd_doctor(),
        "sync-defaults": lambda: cmd_sync_defaults(),
    }
    return dispatch[a.command]() if a.command in dispatch else 1


if __name__ == "__main__":
    raise SystemExit(main())
