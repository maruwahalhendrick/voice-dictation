"""CLI entrypoint for voice-dictate (toggle, retry, test-file, benchmark, add, fix, context, history, learn, doctor)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from voice_dictation.config import (
    DEFAULT_CONFIG_DIR,
    DEFAULT_STATE_DIR,
    add_glossary_term,
    load_config,
    load_corrections,
    load_glossary,
    resolve_api_key,
    save_correction,
)
from voice_dictation.context import DictationContext, gather_context
from voice_dictation.injector import copy_to_clipboard, inject_text, notify, play_cue
from voice_dictation.learner import (
    LearnSuggestions,
    analyze_history,
    apply_suggestions,
    read_history,
)
from voice_dictation.recorder import (
    DEFAULT_LAST_AUDIO_PATH,
    RecorderError,
    RecordingTooShortError,
    is_recording,
    read_state,
    start_recording,
    stop_recording,
    toggle_lock,
)
from voice_dictation.transcriber import (
    TranscriptResult,
    TranscriptionError,
    transcribe_audio,
    transcribe_with_provider,
)
from voice_dictation.vision import (
    DEFAULT_SENSITIVE_PATTERNS,
    VisionCaptureResult,
    capture_active_window_jpeg,
)


def append_history(
    result: TranscriptResult,
    *,
    duration_sec: float | None = None,
    state_dir: Path = DEFAULT_STATE_DIR,
    app_class: str = "",
    window_title: str = "",
    vision_used: bool = False,
) -> None:
    """Append a compact metadata + transcript record to history.jsonl."""
    state_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "provider": result.provider,
        "model": result.model,
        "elapsed_sec": round(result.elapsed_sec, 3),
        "audio_duration_sec": round(duration_sec, 2) if duration_sec is not None else None,
        "text": result.text,
    }
    if app_class:
        record["app_class"] = app_class
    if window_title:
        record["window_title"] = window_title
    if vision_used:
        record["vision_used"] = True
    with open(state_dir / "history.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _capture_vision_if_requested(cfg: dict, ctx: DictationContext, *, enabled: bool) -> VisionCaptureResult:
    vcfg = cfg.get("vision", {})
    if not enabled or not vcfg.get("enabled", True):
        return VisionCaptureResult(image_path=None, skipped_reason="disabled")
    extra = vcfg.get("extra_sensitive_patterns", [])
    patterns = [*DEFAULT_SENSITIVE_PATTERNS, *(str(p) for p in extra if str(p).strip())]
    return capture_active_window_jpeg(
        app_class=ctx.app_class,
        window_title=ctx.window_title,
        max_width=int(vcfg.get("max_width", 1024)),
        jpeg_quality=int(vcfg.get("jpeg_quality", 6)),
        sensitive_patterns=patterns,
    )


def _deliver_result(
    result: TranscriptResult,
    cfg: dict,
    duration_sec: float | None,
    state_dir: Path,
    *,
    vision_used: bool = False,
    ctx: DictationContext | None = None,
) -> None:
    icfg = cfg["injector"]
    append_history(
        result,
        duration_sec=duration_sec,
        state_dir=state_dir,
        app_class=ctx.app_class if ctx else "",
        window_title=ctx.window_title if ctx else "",
        vision_used=vision_used,
    )
    pasted = inject_text(
        result.text,
        auto_paste=bool(icfg.get("auto_paste", True)),
        restore_clipboard=bool(icfg.get("restore_clipboard", False)),
        paste_delay_ms=int(icfg.get("paste_delay_ms", 80)),
    )
    play_cue("done", enabled=bool(icfg.get("sound_feedback", True)))
    preview = result.text[:90] + ("..." if len(result.text) > 90 else "")
    mode_tag = "Vision · " if vision_used else ""
    if pasted:
        notify(
            f"Dictation selesai ({mode_tag}{result.elapsed_sec:.1f}s · {result.provider})",
            preview,
            enabled=bool(icfg.get("notify", True)),
        )
    else:
        copied = copy_to_clipboard(result.text)
        msg = "Disalin ke clipboard (tekan Ctrl+V)" if copied else preview
        notify(
            f"Dictation siap ({mode_tag}{result.elapsed_sec:.1f}s · {result.provider})",
            msg,
            enabled=bool(icfg.get("notify", True)),
        )


def _prepare_vocabulary(
    cfg: dict,
    *,
    config_dir: Path,
    state_dir: Path,
    include_window: bool,
) -> tuple[list[str], str, dict[str, str], DictationContext]:
    glossary = load_glossary(config_dir=config_dir)
    corrections = load_corrections(config_dir=config_dir)
    ctx = gather_context(
        cfg,
        glossary,
        exclude_terms=corrections.keys(),
        include_window=include_window,
        state_dir=state_dir,
    )
    merged_glossary = [*glossary, *ctx.dynamic_terms]
    return merged_glossary, ctx.prompt_hint(), corrections, ctx


def cmd_toggle(
    *,
    config_dir: Path = DEFAULT_CONFIG_DIR,
    state_dir: Path = DEFAULT_STATE_DIR,
    provider_override: str | None = None,
    vision: bool = False,
) -> int:
    cfg = load_config(config_dir=config_dir)
    icfg = cfg["injector"]
    rcfg = cfg["recorder"]
    notify_on = bool(icfg.get("notify", True))
    sound_on = bool(icfg.get("sound_feedback", True))

    try:
        with toggle_lock():
            if not is_recording():
                start_recording(
                    sample_rate=int(rcfg.get("sample_rate", 16000)),
                    channels=int(rcfg.get("channels", 1)),
                    max_duration_sec=int(rcfg.get("max_duration_sec", 300)),
                    vision=vision,
                )
                play_cue("start", enabled=sound_on)
                title = "Merekam suara (Vision)..." if vision else "Merekam suara..."
                notify(title, "Tekan shortcut lagi untuk selesai.", enabled=notify_on, timeout_ms=4000)
                return 0

            prev_state = read_state()
            use_vision = bool(vision or (prev_state and prev_state.vision))
            audio_path, duration = stop_recording(
                min_duration_sec=float(rcfg.get("min_duration_sec", 0.4)),
            )
    except RecordingTooShortError:
        notify("Rekaman terlalu singkat", "Dibatalkan (tidak mengirim ke API).", enabled=notify_on)
        return 0
    except RecorderError as exc:
        play_cue("error", enabled=sound_on)
        notify("Error rekam audio", str(exc), enabled=notify_on)
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    merged_glossary, context_hint, corrections, ctx = _prepare_vocabulary(
        cfg,
        config_dir=config_dir,
        state_dir=state_dir,
        include_window=True,
    )
    vision_cap = _capture_vision_if_requested(cfg, ctx, enabled=use_vision)
    vision_active = vision_cap.image_path is not None

    if vision_active:
        notify("Memproses transkrip (Vision)...", f"Durasi {duration:.1f}s", enabled=notify_on, timeout_ms=10000)
    elif use_vision and vision_cap.skipped_reason.startswith("sensitive:"):
        notify(
            "Memproses transkrip (audio saja)...",
            f"Durasi {duration:.1f}s · Vision dilewati (window sensitif)",
            enabled=notify_on,
            timeout_ms=10000,
        )
    else:
        notify("Memproses transkrip...", f"Durasi {duration:.1f}s", enabled=notify_on, timeout_ms=10000)

    try:
        result = transcribe_audio(
            audio_path,
            merged_glossary,
            cfg,
            provider_override=provider_override,
            config_dir=config_dir,
            context_hint=context_hint,
            corrections=corrections,
            image_path=vision_cap.image_path,
        )
    except TranscriptionError as exc:
        play_cue("error", enabled=sound_on)
        notify("Transkripsi gagal", "Audio disimpan. Jalankan: voice-dictate retry", enabled=notify_on, timeout_ms=4000)
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        vision_cap.cleanup()

    _deliver_result(result, cfg, duration, state_dir, vision_used=vision_active, ctx=ctx)
    print(result.text)
    return 0


def cmd_retry(
    *,
    config_dir: Path = DEFAULT_CONFIG_DIR,
    state_dir: Path = DEFAULT_STATE_DIR,
    provider_override: str | None = None,
    vision: bool = False,
    last_audio_path: Path = DEFAULT_LAST_AUDIO_PATH,
) -> int:
    if not last_audio_path.is_file():
        print(f"Tidak ada file audio terakhir di {last_audio_path}", file=sys.stderr)
        return 1
    cfg = load_config(config_dir=config_dir)
    merged_glossary, context_hint, corrections, ctx = _prepare_vocabulary(
        cfg,
        config_dir=config_dir,
        state_dir=state_dir,
        include_window=True,
    )
    vision_cap = _capture_vision_if_requested(cfg, ctx, enabled=vision)
    vision_active = vision_cap.image_path is not None
    try:
        result = transcribe_audio(
            last_audio_path,
            merged_glossary,
            cfg,
            provider_override=provider_override,
            config_dir=config_dir,
            context_hint=context_hint,
            corrections=corrections,
            image_path=vision_cap.image_path,
        )
    except TranscriptionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        vision_cap.cleanup()
    _deliver_result(result, cfg, None, state_dir, vision_used=vision_active, ctx=ctx)
    print(result.text)
    return 0


def cmd_test_file(
    audio_path: Path,
    *,
    provider: str | None = None,
    model: str | None = None,
    raw: bool = False,
    with_context: bool = False,
    vision: bool = False,
    config_dir: Path = DEFAULT_CONFIG_DIR,
    state_dir: Path = DEFAULT_STATE_DIR,
) -> int:
    if not audio_path.is_file():
        print(f"File tidak ditemukan: {audio_path}", file=sys.stderr)
        return 1
    cfg = load_config(config_dir=config_dir)
    merged_glossary, context_hint, corrections, ctx = _prepare_vocabulary(
        cfg,
        config_dir=config_dir,
        state_dir=state_dir,
        include_window=(with_context or vision),
    )
    vision_cap = _capture_vision_if_requested(cfg, ctx, enabled=vision)
    try:
        result = transcribe_audio(
            audio_path,
            merged_glossary,
            cfg,
            provider_override=provider,
            model_override=model,
            config_dir=config_dir,
            context_hint=context_hint,
            corrections=corrections,
            image_path=vision_cap.image_path,
        )
    finally:
        vision_cap.cleanup()
    if not raw:
        vtag = f" +vision({vision_cap.size_bytes // 1024}KB)" if vision_cap.image_path else ""
        print(f"[{result.provider} / {result.model}{vtag}] {result.elapsed_sec:.2f}s")
    print(result.text)
    return 0


def cmd_benchmark(
    audio_path: Path,
    *,
    config_dir: Path = DEFAULT_CONFIG_DIR,
    state_dir: Path = DEFAULT_STATE_DIR,
) -> int:
    if not audio_path.is_file():
        print(f"File tidak ditemukan: {audio_path}", file=sys.stderr)
        return 1
    cfg = load_config(config_dir=config_dir)
    merged_glossary, context_hint, corrections, _ctx = _prepare_vocabulary(
        cfg,
        config_dir=config_dir,
        state_dir=state_dir,
        include_window=False,
    )
    targets = [
        ("gemini", cfg["gemini"].get("model", "gemini-3.5-transcribe")),
        ("gemini", cfg["gemini"].get("transcribe_model", "gemini-3.5-flash-lite")),
        ("nvidia-whisper", None),
        ("nvidia", cfg["nvidia"].get("model")),
        ("local-whisper", None),
    ]
    print(f"Benchmarking: {audio_path}")
    print("-" * 78)
    for provider, model in targets:
        label = f"{provider}:{model or 'faster-whisper-base'}"
        try:
            res = transcribe_with_provider(
                provider,
                audio_path,
                merged_glossary,
                cfg,
                model_override=model,
                config_dir=config_dir,
                context_hint=context_hint,
                corrections=corrections,
            )
            print(f"[PASS] {res.elapsed_sec:5.2f}s | {label}")
            print(f"       -> {res.text}")
        except Exception as exc:
            print(f"[FAIL] ----- | {label} -> {exc}")
    return 0


def cmd_add(terms: list[str], *, config_dir: Path = DEFAULT_CONFIG_DIR) -> int:
    added: list[str] = []
    skipped: list[str] = []
    for term in terms:
        if add_glossary_term(term, config_dir=config_dir):
            added.append(term.strip())
        else:
            skipped.append(term.strip())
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


def cmd_context(
    *,
    refresh: bool = False,
    config_dir: Path = DEFAULT_CONFIG_DIR,
    state_dir: Path = DEFAULT_STATE_DIR,
) -> int:
    cfg = load_config(config_dir=config_dir)
    glossary = load_glossary(config_dir=config_dir)
    corrections = load_corrections(config_dir=config_dir)
    ctx = gather_context(
        cfg,
        glossary,
        exclude_terms=corrections.keys(),
        include_window=True,
        state_dir=state_dir,
        force_refresh=refresh,
    )
    print("=== voice-dictate context ===")
    print(f"Capture time   : {ctx.elapsed_ms:.1f} ms")
    print(f"Active app     : {ctx.app_class or '(none)'}")
    print(f"Window title   : {ctx.window_title or '(none)'}")
    print(f"Workspace CWD  : {ctx.cwd_name or '(none)'}")
    print(f"Prompt hint    : {ctx.prompt_hint() or '(none)'}")
    print(f"Static glossary: {len(glossary)} terms")
    print(f"Dynamic terms  : {len(ctx.dynamic_terms)} terms -> {', '.join(ctx.dynamic_terms) if ctx.dynamic_terms else '(none)'}")
    print(f"Corrections    : {len(corrections)} rules")
    for w, r in corrections.items():
        print(f"  {w} -> {r}")
    return 0


def cmd_history(
    *,
    limit: int = 20,
    state_dir: Path = DEFAULT_STATE_DIR,
) -> int:
    records = read_history(state_dir=state_dir, limit=limit)
    if not records:
        print("Belum ada histori dikte.")
        return 0
    print(f"=== voice-dictate history (last {len(records)}) ===")
    for idx, rec in enumerate(records, start=1):
        ts_raw = str(rec.get("timestamp_utc", ""))
        try:
            ts_local = datetime.fromisoformat(ts_raw).astimezone().strftime("%m-%d %H:%M")
        except Exception:
            ts_local = ts_raw[:16]
        prov = rec.get("provider", "?")
        dur = rec.get("audio_duration_sec")
        dur_s = f"{dur:.0f}s" if isinstance(dur, (int, float)) else "-"
        el = rec.get("elapsed_sec")
        el_s = f"{el:.1f}s" if isinstance(el, (int, float)) else "-"
        vtag = " [V]" if rec.get("vision_used") else ""
        print(f"{idx:2d}. [{ts_local} | {prov} | {dur_s}->{el_s}{vtag}] {rec.get('text', '')}")
    return 0


def cmd_learn(
    *,
    limit: int = 50,
    dry_run: bool = False,
    apply_all: bool = False,
    config_dir: Path = DEFAULT_CONFIG_DIR,
    state_dir: Path = DEFAULT_STATE_DIR,
) -> int:
    cfg = load_config(config_dir=config_dir)
    records = read_history(state_dir=state_dir, limit=limit)
    if not records:
        print("Belum ada histori dikte untuk dipelajari.")
        return 0

    try:
        sug = analyze_history(records, cfg, config_dir=config_dir)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"=== voice-dictate learn ({sug.analyzed_count} records · {sug.elapsed_sec:.2f}s) ===")
    print(f"Ringkasan: {sug.summary}")

    if not sug.new_terms and not sug.corrections:
        print("\nTidak ada istilah atau koreksi baru yang perlu ditambahkan — glossary sudah rapi!")
        return 0

    if sug.new_terms:
        print(f"\n-- Saran istilah baru untuk glossary.txt ({len(sug.new_terms)}) --")
        for idx, term in enumerate(sug.new_terms, start=1):
            print(f"  T{idx}. {term}")

    if sug.corrections:
        print(f"\n-- Saran koreksi otomatis untuk corrections.json ({len(sug.corrections)}) --")
        for idx, c in enumerate(sug.corrections, start=1):
            extra = f" ({c.reason})" if c.reason else ""
            print(f"  C{idx}. '{c.wrong}' -> '{c.right}'{extra}")

    if dry_run:
        print("\n[dry-run] Tidak ada file yang diubah. Jalankan `voice-dictate learn --apply` untuk menerapkan.")
        return 0

    should_apply = apply_all
    if not should_apply:
        if not sys.stdin.isatty():
            print("\n[non-interactive] Jalankan `voice-dictate learn --apply` untuk menerapkan saran di atas.")
            return 0
        answer = input("\nTerapkan semua saran di atas? [y/N]: ").strip().lower()
        should_apply = answer in ("y", "ya", "yes", "a", "all")

    if not should_apply:
        print("Dibatalkan (tidak ada perubahan).")
        return 0

    added_terms, added_corrs = apply_suggestions(sug, config_dir=config_dir, state_dir=state_dir)
    print(
        f"\nSelesai! Ditambahkan {len(added_terms)} istilah ke glossary.txt "
        f"dan {len(added_corrs)} aturan ke corrections.json."
    )
    return 0


def cmd_doctor(
    *,
    config_dir: Path = DEFAULT_CONFIG_DIR,
    state_dir: Path = DEFAULT_STATE_DIR,
) -> int:
    cfg = load_config(config_dir=config_dir)
    glossary = load_glossary(config_dir=config_dir)
    corrections = load_corrections(config_dir=config_dir)
    hist_count = len(read_history(state_dir=state_dir, limit=0))
    ctx = gather_context(
        cfg,
        glossary,
        exclude_terms=corrections.keys(),
        include_window=True,
        state_dir=state_dir,
    )
    print("=== voice-dictate doctor ===")
    print(f"Config dir     : {config_dir}")
    print(f"Provider chain : {cfg['provider_chain']}")
    print(f"Glossary terms : {len(glossary)} static + {len(ctx.dynamic_terms)} dynamic ({ctx.elapsed_ms:.1f} ms)")
    print(f"Corrections    : {len(corrections)} rules")
    print(f"History log    : {hist_count} entries")
    print(f"Context aware  : {'ON' if cfg.get('context', {}).get('enabled', True) else 'OFF'}")
    vcfg = cfg.get("vision", {})
    vstatus = f"READY ({vcfg.get('model', 'gemini-3.5-flash-lite')}, privacy guard ON)" if vcfg.get("enabled", True) else "OFF"
    print(f"Vision mode    : {vstatus}")
    print("\n-- System binaries --")
    for binary in ("ffmpeg", "pw-record", "arecord", "xclip", "xsel", "xdotool", "xprop", "notify-send", "paplay"):
        path = shutil.which(binary)
        status = f"OK ({path})" if path else "MISSING"
        print(f"  {binary:12s}: {status}")
    print("\n-- Providers --")
    for prov in ("gemini", "nvidia-whisper", "nvidia", "openai-whisper"):
        has_key = bool(resolve_api_key(prov, config_dir=config_dir))
        print(f"  {prov:14s}: {'KEY OK' if has_key else 'NO KEY'}")
    lcfg = cfg["local_whisper"]
    lw_ok = Path(lcfg["python_bin"]).is_file() and Path(lcfg["model_dir"]).is_dir()
    print(f"  {'local-whisper':14s}: {'READY' if lw_ok else 'MISSING'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voice-dictate", description="Low-latency multi-provider voice dictation")
    sub = parser.add_subparsers(dest="command", required=True)

    p_toggle = sub.add_parser("toggle", help="Start or stop recording and auto-paste transcript")
    p_toggle.add_argument("--provider", default=None, help="Force a specific provider")
    p_toggle.add_argument("--vision", action="store_true", help="Attach active-window screenshot to disambiguate names")

    p_retry = sub.add_parser("retry", help="Retry transcription on last captured audio")
    p_retry.add_argument("--provider", default=None, help="Force a specific provider")
    p_retry.add_argument("--vision", action="store_true", help="Attach active-window screenshot to disambiguate names")

    p_test = sub.add_parser("test-file", help="Transcribe a WAV/OGG/MP3 file and print output")
    p_test.add_argument("audio_file", type=Path)
    p_test.add_argument("--provider", default=None)
    p_test.add_argument("--model", default=None)
    p_test.add_argument("--raw", action="store_true", help="Print only the transcript text (for Hermes/scripts)")
    p_test.add_argument("--with-context", action="store_true", help="Also include active X11 window context")
    p_test.add_argument("--vision", action="store_true", help="Also capture active X11 window screenshot for Gemini Vision")

    p_bench = sub.add_parser("benchmark", help="Benchmark all configured providers on one audio file")
    p_bench.add_argument("audio_file", type=Path)

    p_add = sub.add_parser("add", help="Add one or more terms to personal glossary.txt")
    p_add.add_argument("terms", nargs="+", help="Term(s) to add (e.g. Katsyaa)")

    p_fix = sub.add_parser("fix", help="Save deterministic wrong -> right replacement and add right to glossary")
    p_fix.add_argument("wrong", help="Misheard word/phrase (e.g. kapersky)")
    p_fix.add_argument("right", help="Correct spelling (e.g. Katsyaa)")

    p_ctx = sub.add_parser("context", help="Inspect live active-window and harvested workspace/session context")
    p_ctx.add_argument("--refresh", action="store_true", help="Bypass context cache and re-harvest now")

    p_hist = sub.add_parser("history", help="Show recent dictation history from history.jsonl")
    p_hist.add_argument("-n", "--limit", type=int, default=20, help="Number of recent entries to display")

    p_learn = sub.add_parser("learn", help="Analyze dictation history to learn new glossary terms and safe corrections")
    p_learn.add_argument("-n", "--limit", type=int, default=50, help="Number of recent history entries to analyze")
    p_learn.add_argument("--dry-run", action="store_true", help="Preview suggestions without modifying files")
    p_learn.add_argument("--apply", action="store_true", help="Apply all safe suggestions without prompting")

    sub.add_parser("doctor", help="Check audio tools, X11 utilities, context, and provider credentials")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "toggle":
        return cmd_toggle(provider_override=args.provider, vision=args.vision)
    if args.command == "retry":
        return cmd_retry(provider_override=args.provider, vision=args.vision)
    if args.command == "test-file":
        return cmd_test_file(
            args.audio_file,
            provider=args.provider,
            model=args.model,
            raw=args.raw,
            with_context=args.with_context,
            vision=args.vision,
        )
    if args.command == "benchmark":
        return cmd_benchmark(args.audio_file)
    if args.command == "add":
        return cmd_add(args.terms)
    if args.command == "fix":
        return cmd_fix(args.wrong, args.right)
    if args.command == "context":
        return cmd_context(refresh=args.refresh)
    if args.command == "history":
        return cmd_history(limit=args.limit)
    if args.command == "learn":
        return cmd_learn(limit=args.limit, dry_run=args.dry_run, apply_all=args.apply)
    if args.command == "doctor":
        return cmd_doctor()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
