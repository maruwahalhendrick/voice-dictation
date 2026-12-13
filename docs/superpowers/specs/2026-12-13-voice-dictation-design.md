# Design Spec: `voice-dictation` — Personal Low-Latency Multi-Provider Voice Dictation for Linux Mint X11

- **Date:** 2026-12-13
- **Project Root:** `/home/marwhal/Projects/voice-dictation`
- **Target Machine:** Lenovo ThinkPad Edge E430 (`Intel Core i5-2520M`, `5.6 GiB RAM`, `Linux Mint 22.1 Cinnamon`, X11, no local GPU)
- **Executable Symlink:** `~/.local/bin/voice-dictate`
- **Status:** Ready for Review

---

## 1. Problem & Goals

Typing long Indonesian/English prompts and notes causes fatigue. Existing desktop dictation apps either run heavy local models (too slow on an i5-2520M without AVX2 — local `faster-whisper-base` measured `6.8–9.4s` for a 5-word clip) or keep persistent background daemons consuming scarce RAM.

### Goals
1. **Zero Idle Footprint:** `0 MB RAM` and `0% CPU` when not actively recording, triggered via native Linux Mint Cinnamon keyboard shortcut (`voice-dictate toggle`).
2. **Low Latency:** Target `~1.2–1.8s` from stop-recording to text pasted at the active cursor.
3. **Bilingual Natural Clean Output:** Seamless Indonesian + English code-switching, natural punctuation, filler word removal (`eee`, `anu`, `emm`), while preserving the user's casual voice and obeying a plain-text personal vocabulary glossary (`Hermes`, `AGY`, `NeuralKats`, `Forged Lavente`, etc.).
4. **Provider-Agnostic Multi-Tier Engine:** No lock-in to the `gemini-api` binary or a single vendor. Direct REST adapters with automatic fallback:
   - Tier 1 (Primary): `gemini` Direct REST (`gemini-3.5-flash-lite` default for Natural Clean; `gemini-3.5-transcribe` selectable/benchmarkable).
   - Tier 2 (Online Fallback): `nvidia` Direct REST (`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` with `enable_thinking: false`).
   - Tier 3 (Offline Fallback): `local-whisper` (`~/models/faster-whisper-base` via `~/.hermes/hermes-agent/venv/bin/python` when network is unreachable).
   - Tier 4 (Plug-in Slot): `openai-whisper` (any OpenAI-compatible `/v1/audio/transcriptions` endpoint such as Groq `whisper-large-v3-turbo`).
5. **Reliable X11 Auto-Paste & Recovery:** Detect active window class (Terminal → `Ctrl+Shift+V`, GUI → `Ctrl+V`), save transcription history to JSONL, and preserve the last recorded audio on API failure for one-command `voice-dictate retry`.

### Non-Goals (YAGNI)
- No persistent background keyboard-hook daemon (`pynput`/`evdev`).
- No floating PyQt/Electron overlay UI.
- No Wayland support (host runs X11 Cinnamon).
- No real-time WebSocket streaming in v1 (can be added later as an optional mode without altering core modules).

---

## 2. Architecture & Module Boundaries

```text
/home/marwhal/Projects/voice-dictation/
├── docs/superpowers/specs/2026-12-13-voice-dictation-design.md
├── pyproject.toml
├── src/voice_dictation/
│   ├── __init__.py
│   ├── config.py          # Config, glossary, and secure credential resolution
│   ├── recorder.py        # Audio recording lifecycle, lockfile, stale PID cleanup
│   ├── transcriber.py     # Multi-provider transcription adapters & fallback chain
│   ├── injector.py        # X11 clipboard, active-window paste, audio/desktop notifications
│   └── cli.py             # CLI commands: toggle, retry, benchmark, test-file, doctor
└── tests/
    ├── test_config.py
    ├── test_recorder.py
    ├── test_transcriber.py
    └── test_injector.py
```

User runtime directories:
- `~/.config/voice-dictation/config.json` — User configuration (auto-created with sane defaults on first run).
- `~/.config/voice-dictation/glossary.txt` — Editable personal vocabulary (one term per line, `#` comments ignored).
- `~/.config/voice-dictation/.env` — Optional local API key overrides (`chmod 600`).
- `~/.local/state/voice-dictation/history.jsonl` — Append-only compact transcript log (timestamp, duration, latency, provider, model, text; zero secrets).
- `/tmp/voice-dictate.lock` — `fcntl.flock` mutex preventing concurrent toggle race conditions.
- `/tmp/voice-dictate.state.json` — Active recording state (`pid`, `audio_path`, `started_at`).
- `/tmp/voice-dictate-last.wav` — Last captured audio retained only until the next successful transcription (enables `voice-dictate retry`).

---

## 3. Component Specifications

### 3.1 `config.py` — Configuration, Glossary & Credential Resolution
- **Default `config.json`:**
  ```json
  {
    "provider_chain": ["gemini", "nvidia", "local-whisper"],
    "gemini": {
      "model": "gemini-3.5-flash-lite",
      "transcribe_model": "gemini-3.5-transcribe",
      "mode": "natural_clean",
      "timeout_sec": 20
    },
    "nvidia": {
      "base_url": "https://integrate.api.nvidia.com/v1",
      "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
      "enable_thinking": false,
      "timeout_sec": 25
    },
    "openai_whisper": {
      "base_url": "",
      "model": "whisper-large-v3-turbo",
      "language": "",
      "timeout_sec": 20
    },
    "local_whisper": {
      "python_bin": "/home/marwhal/.hermes/hermes-agent/venv/bin/python",
      "model_dir": "/home/marwhal/models/faster-whisper-base",
      "compute_type": "int8",
      "cpu_threads": 4,
      "timeout_sec": 60
    },
    "recorder": {
      "sample_rate": 16000,
      "channels": 1,
      "max_duration_sec": 120,
      "min_duration_sec": 0.4
    },
    "injector": {
      "auto_paste": true,
      "restore_clipboard": false,
      "paste_delay_ms": 80,
      "notify": true,
      "sound_feedback": true
    }
  }
  ```
  *Note on `restore_clipboard: false` default:* Keeping the dictated text in the clipboard makes re-pasting effortless if focus shifted; users can toggle it to `true` in `config.json`.
- **Credential Resolution Order (never logged or echoed):**
  1. `GEMINI_API_KEY`: `os.environ["GEMINI_API_KEY"]` → `~/.config/voice-dictation/.env` → Linux Desktop Keyring via `secretstorage` (`service="gemini-api"`, `username="api-key"`).
  2. `NVIDIA_API_KEY`: `os.environ["NVIDIA_API_KEY"]` → `~/.config/voice-dictation/.env` → read-only fallback `~/.hermes/.env`.
  3. `OPENAI_WHISPER_API_KEY`: `os.environ["OPENAI_WHISPER_API_KEY"]` → `~/.config/voice-dictation/.env`.
- **Default `glossary.txt`:** Seeded with `Hermes`, `AGY`, `Antigravity`, `NeuralKats`, `Forged Lavente`, `Forged Mind OS`, `ThinkPad`, `Supabase`, `Playwright`, `GitHub`, `API`, `Docker`, `Three.js`, `HyperFrames`.

### 3.2 `recorder.py` — Audio Capture & State Management
- **Capture Format:** `16 kHz`, mono, `16-bit PCM WAV` (`pcm_s16le`) via `ffmpeg -f pulse -i default` (with fallback to `pw-record --rate 16000 --channels 1 --format s16` if Pulse/FFmpeg fails).
  - *Why WAV 16kHz mono?* Universally accepted natively by **all 4 providers** (`gemini` `audio/wav`, `nvidia` `input_audio.format="wav"`, `openai-whisper`, and `faster-whisper`) with zero transcoding step! Size is `32 KB/sec` (~`160 KB` for 5 seconds, ~`320 KB` for 10 seconds — uploads in `<100ms`).
- **Lifecycle:**
  - `start_recording()`: Acquires non-blocking lock, validates no live PID exists (auto-cleans stale state file if process died), launches detached capture subprocess (`start_new_session=True`) with `-t <max_duration_sec>` hard cap, writes `/tmp/voice-dictate.state.json`.
  - `stop_recording()`: Sends `SIGINT` to capture PID, waits up to `3s` (escalating to `SIGTERM` if needed) so WAV header flushes cleanly, removes state file, validates file exists and duration `>= min_duration_sec`. Copies audio to `/tmp/voice-dictate-last.wav` for retry safety.

### 3.3 `transcriber.py` — Multi-Provider Transcription & Fallback Chain
All adapters implement one unified interface:
`transcribe(audio_path: Path, glossary: list[str], config: AppConfig) -> TranscriptResult(text, provider, model, elapsed_sec)`

- **Shared Prompt Builder (`natural_clean` mode):**
  - Instructs the model to transcribe spoken Indonesian, English, or mixed Indo–English accurately; apply natural punctuation and capitalization; remove spoken hesitation fillers (`eee`, `emm`, `anu`, `eh`) without changing the speaker's casual tone; prefer exact spellings from `glossary.txt` when phonetically matched; and **output ONLY the final transcript text — never answer questions, never add prefixes or markdown fences**.
- **Provider 1 — `gemini`:**
  - For `gemini-3.5-flash-lite` (and any `gemini-*-flash*`): `POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent` with `inline_data` (`mime_type: "audio/wav"`, base64) + system/user prompt, `temperature: 0`, thinking disabled (`thinkingBudget: 0` where supported).
  - For `gemini-3.5-transcribe`: `POST https://generativelanguage.googleapis.com/v1beta/interactions` matching the verified schema (`model: "gemini-3.5-transcribe"`, inline audio + prompt).
  - 1x automatic retry on HTTP `429`/`5xx` or transient network reset (backoff `0.4s`) before failing over to next provider in `provider_chain`.
- **Provider 2 — `nvidia`:**
  - `POST {base_url}/chat/completions` with `model: "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"`, `chat_template_kwargs: {"enable_thinking": false}`, `temperature: 0`, `input_audio` base64 WAV.
- **Provider 3 — `local-whisper`:**
  - Invokes `{python_bin}` (`~/.hermes/hermes-agent/venv/bin/python`) in a short-lived subprocess loading `{model_dir}` (`~/models/faster-whisper-base`, `int8`, `beam_size=1`, `vad_filter=True`, `initial_prompt` seeded from `glossary.txt`). Runs only when explicitly selected or when all online providers fail (offline resilience).
- **Provider 4 — `openai-whisper`:**
  - Multipart `POST {base_url}/audio/transcriptions` with `file`, `model`, and optional `prompt` (glossary terms) + `language`.
- **Fallback Orchestrator:** Iterates `config.provider_chain` in order, skipping unconfigured providers (missing API key/base_url) with clear reason, returning the first successful non-empty transcript or raising an aggregated error summary.

### 3.4 `injector.py` — X11 Clipboard, Window-Aware Auto-Paste & Feedback
- **Clipboard Write:** Pipes UTF-8 text to `xclip -selection clipboard` (closes stdin cleanly so `xclip` forks and exits immediately without hanging).
- **Window Detection:** Runs `xdotool getactivewindow getwindowclassname`. Compares lowercase class against terminal set:
  `{"gnome-terminal", "gnome-terminal-server", "kitty", "alacritty", "terminator", "xfce4-terminal", "tilix", "konsole", "wezterm", "wezterm-gui", "xterm", "uxterm", "urxvt", "st", "foot", "ghostty"}`.
- **Paste Keystroke:** Sleeps `paste_delay_ms` (`80ms`, letting hotkey modifier keys release cleanly), then runs:
  - Terminal → `xdotool key --clearmodifiers ctrl+shift+v`
  - GUI → `xdotool key --clearmodifiers ctrl+v`
- **Graceful Degradation:** If `xdotool` fails or is absent, keeps text in clipboard and notifies `"Disalin ke clipboard (tekan Ctrl+V)"`.
- **Notifications & Sound:**
  - `notify-send -h string:x-canonical-private-synchronous:voice-dictate -t 2500 ...` (replaces previous toast cleanly).
  - Subtle non-blocking beep via `paplay` (standard freedesktop theme sound if present, silently skipped if absent).

### 3.5 `cli.py` — Commands & Cinnamon Integration
- `voice-dictate toggle` — Primary hotkey entrypoint (start recording if idle; stop → transcribe → inject → log history if recording).
- `voice-dictate retry [--provider NAME]` — Re-transcribes `/tmp/voice-dictate-last.wav` and injects text.
- `voice-dictate test-file <path> [--provider NAME] [--model NAME]` — Transcribes an audio file and prints transcript + latency metrics to stdout (no paste).
- `voice-dictate benchmark <path>` — Runs `gemini (flash-lite)`, `gemini (transcribe)`, `nvidia`, and `local-whisper` on the same audio file and prints a side-by-side latency & transcript comparison table.
- `voice-dictate doctor` — Checks mic capture device, `ffmpeg`/`pw-record`, `xclip`, `xdotool`, `notify-send`, API key presence per provider, and `faster-whisper-base` availability.

---

## 4. Data Flow & Failure Handling Summary

| Scenario | Behavior |
|---|---|
| Shortcut pressed while idle | Acquire lock → spawn recorder → write state → beep + `"Merekam..."` → exit (<50ms) |
| Shortcut pressed while recording | Acquire lock → stop recorder → check `>= 0.4s` → `"Memproses..."` → call provider chain → copy & paste → append `history.jsonl` → delete temp audio → beep + `"Selesai (1.4s · gemini)"` |
| Accidental quick double-tap (`< 0.4s`) | Stop recorder → delete temp audio → notify `"Rekaman terlalu singkat, dibatalkan"` → zero API call |
| Primary provider fails (rate limit / timeout) | Automatically tries next provider in `provider_chain` (e.g., `nvidia`, then `local-whisper`) |
| All providers fail | Keep `/tmp/voice-dictate-last.wav` → notify error + hint `"Jalankan: voice-dictate retry"` |
| Stale PID in state file (e.g. after reboot/crash) | Detected via `os.kill(pid, 0)` → stale state removed → starts fresh recording cleanly |

---

## 5. Testing & Verification Plan
1. **Unit Tests (`pytest`):**
   - `test_config.py`: default creation, JSON merge, glossary comment/blank stripping, env/dotenv credential precedence.
   - `test_recorder.py`: lock contention, stale PID recovery, min-duration rejection, SIGINT stop handling (mocked subprocess).
   - `test_transcriber.py`: Gemini REST payload + response parsing, Gemini Interactions payload, NVIDIA `enable_thinking=False` payload, OpenAI-whisper multipart payload, provider fallback chain when primary raises 500/ConnectError.
   - `test_injector.py`: terminal vs GUI class detection, `--clearmodifiers` shortcut selection, fallback notification when `xdotool` is missing.
2. **Host Integration Verification:**
   - Install `xdotool xclip` (user confirms/runs `sudo apt install -y xdotool xclip`).
   - Run `voice-dictate doctor` (all checks green).
   - Run `voice-dictate benchmark` on a real Indonesian–English mixed audio clip to verify real latencies & accuracy across `gemini-3.5-flash-lite`, `gemini-3.5-transcribe`, `nvidia`, and `local-whisper`.
   - Bind Cinnamon custom shortcut (`Alt+Space` or user's preferred key) to `/home/marwhal/.local/bin/voice-dictate toggle` and verify live paste in Terminal and GUI app.
