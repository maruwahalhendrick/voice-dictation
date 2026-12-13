# Voice Dictation Implementation Plan

> **For agentic workers:** Execute task-by-task using strict TDD (`unittest` stdlib) and commit after each completed component.

**Goal:** Build `voice-dictate`, a zero-idle-RAM, low-latency, multi-provider voice dictation CLI for Linux Mint Cinnamon X11 with Indonesian–English Natural Clean output and automatic cursor paste.

**Architecture:** Five isolated Python 3.12 modules (`config.py`, `recorder.py`, `transcriber.py`, `injector.py`, `cli.py`) invoked on demand by a Cinnamon keyboard shortcut via `~/.local/bin/voice-dictate toggle`. Captures 16 kHz mono WAV natively compatible with all 4 providers (`gemini` direct REST → `nvidia` NIM fallback → `local-whisper` offline fallback + `openai-whisper` slot).

**Tech Stack:** Python 3.12 stdlib + `httpx` (already installed), `ffmpeg` / `pw-record`, `xclip`, `xdotool`, `notify-send`, `paplay`, `secretstorage` (Linux keyring).

---

## File Map
- Create: `pyproject.toml` — Lightweight package metadata (zero external build complexity).
- Create: `src/voice_dictation/__init__.py` — Package version and public exports.
- Create: `src/voice_dictation/config.py` + `tests/test_config.py` — Config defaults, `glossary.txt`, `.env` & keyring credential resolution.
- Create: `src/voice_dictation/recorder.py` + `tests/test_recorder.py` — `ffmpeg`/`pw-record` WAV capture, `fcntl.flock`, stale PID cleanup, duration check.
- Create: `src/voice_dictation/transcriber.py` + `tests/test_transcriber.py` — Unified 4-provider transcription + fallback chain + Natural Clean glossary prompt.
- Create: `src/voice_dictation/injector.py` + `tests/test_injector.py` — X11 clipboard write, Terminal vs GUI active-window paste, notifications, sound feedback.
- Create: `src/voice_dictation/cli.py` + `tests/test_cli.py` — `toggle`, `retry`, `test-file`, `benchmark`, `doctor` subcommands + `~/.local/bin/voice-dictate` launcher.

---

### Task 1: Package Scaffold
- [ ] Create `pyproject.toml` and `src/voice_dictation/__init__.py`.
- [ ] Commit scaffold + plan.

### Task 2: `config.py` (TDD)
- [ ] Write `tests/test_config.py` covering default `config.json` bootstrap, deep-merge overrides, `glossary.txt` comment/blank filtering, and credential precedence (`env` > local `.env` > fallback `.env` / keyring).
- [ ] Run `PYTHONPATH=src python3 -m unittest tests/test_config.py -v` → verify FAIL.
- [ ] Implement `src/voice_dictation/config.py`.
- [ ] Run tests → verify PASS, commit.

### Task 3: `recorder.py` (TDD)
- [ ] Write `tests/test_recorder.py` covering start/stop state file lifecycle, stale PID auto-cleanup, min-duration rejection, and `/tmp/voice-dictate-last.wav` preservation.
- [ ] Run `PYTHONPATH=src python3 -m unittest tests/test_recorder.py -v` → verify FAIL.
- [ ] Implement `src/voice_dictation/recorder.py`.
- [ ] Run tests → verify PASS, commit.

### Task 4: `transcriber.py` (TDD)
- [ ] Write `tests/test_transcriber.py` covering prompt generation with glossary, Gemini `generateContent` (`flash-lite`) & `interactions` (`transcribe`) payloads, NVIDIA `enable_thinking=False` payload, OpenAI-whisper multipart payload, local-whisper subprocess adapter, and automatic provider failover on error.
- [ ] Run `PYTHONPATH=src python3 -m unittest tests/test_transcriber.py -v` → verify FAIL.
- [ ] Implement `src/voice_dictation/transcriber.py`.
- [ ] Run tests → verify PASS, commit.

### Task 5: `injector.py` (TDD)
- [ ] Write `tests/test_injector.py` covering Terminal vs GUI window class detection, `xclip` clipboard injection, `xdotool key --clearmodifiers` paste selection, and graceful fallback when `xdotool` is absent.
- [ ] Run `PYTHONPATH=src python3 -m unittest tests/test_injector.py -v` → verify FAIL.
- [ ] Implement `src/voice_dictation/injector.py`.
- [ ] Run tests → verify PASS, commit.

### Task 6: `cli.py`, Launcher Symlink & Live Verification
- [ ] Write `tests/test_cli.py` covering `toggle`, `retry`, `test-file`, `doctor`, and `history.jsonl` append.
- [ ] Implement `src/voice_dictation/cli.py` and install executable launcher `~/.local/bin/voice-dictate`.
- [ ] Run full test suite: `PYTHONPATH=src python3 -m unittest discover -s tests -v`.
- [ ] Run live `voice-dictate doctor` and `voice-dictate benchmark` on Indonesian–English audio to confirm real latencies & accuracy.
- [ ] Commit final work.
