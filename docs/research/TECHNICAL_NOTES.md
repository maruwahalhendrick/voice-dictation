# Voice Dictation — Plug-and-Play Cross-Platform Architecture & Technical Notes

> **Document Status:** Living Architecture & Technical Design Note  
> **Product Goal:** Deliver the exact lightweight, sub-3s, ID–EN code-switching intuition of our Linux engine as a **plug-and-play installable app** across **Android, Linux (X11/Wayland), Windows, and macOS**, with zero CLI setup, BYOK cloud flexibility, optional one-click offline Whisper, and periodic LLM-driven self-tuning.

---

## 1. Core Design Principles

1. **Zero-CLI Onboarding:** Install → open → paste API key(s) → test 1 sentence → start dictating in any app.
2. **Separation of Fast Path vs. Learning Path:**
   - **Real-Time Hot Path (`<2.5s`):** Audio capture → Bounded Context Glossary (`≤28` terms) → Primary/Fallback ASR → `<1 ms` Deterministic Cleaner & Single-Pass O(N) Corrections → Instant Paste/Commit. *No blocking LLM rewrite on every utterance.*
   - **Periodic Learning Path (Async / Background):** Every `N` dictations (e.g., 25–30) or weekly (or manual "Learn Now"), an auxiliary reasoning LLM audits recent history + user edits to propose safe glossary/correction updates.
3. **Lightweight by Construction:** Never ship a 300–500 MB Electron shell. Keep desktop RAM `<60 MB` idle and Android APK lean (`<15 MB` base even with native Whisper runtime, or `<1 MB` cloud-first with on-demand native/model download).
4. **Public-Safe Defaults:** Separate personal dictionaries (`Maruwahal Hendrick`, `Katsyaa`, `CV HMW Stuff`) from the public installer; ship clean domain starter packs (*General ID–EN*, *Software/AI Dev*, *Academic*, *Business*).

---

## 2. Target Cross-Platform Architecture

```mermaid
flowchart TB
    subgraph Clients["Thin OS-Native Shells (Consistent Feel Everywhere)"]
        AND["Android IME (Keyboard)\nMic Hold/Tap + Quick Undo\nZero-bloat Native Java/Kotlin"]
        DESK["Desktop App (Linux / Windows / macOS)\nTauri v2 (Rust + Native WebView)\nGlobal Hotkey + Floating Pill HUD + Tray"]
    end

    subgraph Core["Shared Core Engine (Spec-Identical Logic)"]
        REC["Audio Capture (16kHz Mono PCM WAV)\nVAD Trim + Min/Max Duration Guard"]
        CTX["Context Engine (OS Adapter)\nActive App/Window + Safe Session Terms\n(PLANNER/System Only, Anti-Feedback-Loop)"]
        ROUTER["Fail-Fast Multi-Provider Router\nAdaptive WAV Timeout + Circuit Breaker"]
        CLEAN["Deterministic Post-Processor (<1ms)\nFiller/Stutter Cleaner + O(N) Single-Pass Rules"]
        LEARN["Periodic Auto-Learn Scheduler\nHistory + User-Edit Diff -> Aux LLM -> Safety Gate"]
    end

    subgraph Providers["Pluggable ASR & Auxiliary LLM Backends (BYOK)"]
        GEM["Google AI Studio / Gemini API\nASR: gemini-3.5-transcribe / flash-lite\nAux LLM: Gemini 3.5 / Auto-Discovered Models"]
        NIM["NVIDIA NIM API\nASR: Whisper Large v3 (gRPC/REST)\nAux LLM: Nemotron 3.5 Super VL / NIM Models"]
        OFF["Optional Offline Whisper (On-Demand Download)\nTiny (~40-75MB) / Base (~75-145MB) / Small (~250-490MB)\nwhisper.cpp (GGML q5_1/q8_0) or Sherpa-ONNX"]
    end

    Clients --> REC --> ROUTER
    CTX --> ROUTER
    ROUTER --> GEM
    ROUTER --> NIM
    ROUTER --> OFF
    ROUTER --> CLEAN --> Clients
    CLEAN -.->|JSONL Telemetry + Edit Diff| LEARN
    LEARN -.->|Periodic Audit| GEM
    LEARN -.->|Periodic Audit| NIM
    LEARN -.->|Safety-Gated Rules + Undo| CLEAN
```

---

## 3. Plug-and-Play User Experience Flow (4-Step Onboarding)

Applies identically to **Android (`SettingsActivity` Wizard)** and **Desktop (Tauri Onboarding Window)**:

1. **Step 1 — Connect API Keys (BYOK):**
   - Inputs for **Google AI Studio (Gemini API Key)** and **NVIDIA NIM API Key** (at least one key OR offline Whisper required).
   - **"Test Connection" button:** pings live endpoint and auto-discovers available transcription & auxiliary LLM models (`/v1beta/models` for Gemini, `/v1/models` for NVIDIA NIM) so users are never trapped by deprecated hardcoded model IDs.
   - Keys stored securely: Android `EncryptedSharedPreferences` / Keystore; Linux `SecretService` (GNOME Keyring); Windows DPAPI / Credential Manager; macOS Keychain.
2. **Step 2 — Optional Offline Whisper Download:**
   - Clear cards showing model size, RAM requirement, and relative speed/accuracy:
     - **Whisper Tiny (`q5_1`, ~32–45 MB)** — ultra-fast emergency offline fallback for low-RAM phones/laptops.
     - **Whisper Base (`q5_1`, ~60–75 MB)** — balanced default offline fallback.
     - **Whisper Small (`q5_1`, ~190–250 MB)** — higher Indonesian–English accuracy for devices with ≥4 GB free RAM.
   - Resumable HTTP download with SHA-256 verification, progress bar, and one-tap **Delete Model** to reclaim storage.
3. **Step 3 — Guided Glossary Check:**
   - User selects starter pack(s) (*Software/AI*, *Kampus/Akademik*, *Bisnis/UMKM*, *Kosong*) and adds 3–10 personal names/brands/projects.
   - Displays a clear live badge: `Core Prompt Budget: 14 / 28 terms` so users understand why keeping the core glossary concise protects accuracy.
4. **Step 4 — Live Mic & Paste Calibration:**
   - One-sentence guided test verifying microphone permission, IME/accessibility paste permission, and audio cue latency.

---

## 4. Periodic Auto-Learn & Self-Tuning Engine (Multi-LLM)

Upgrades the existing manual `src/voice_dictation/learner.py` into a **safe, periodic, provider-agnostic self-tuning loop**:

### 4.1 Supported Auxiliary LLMs
The learner adapter abstracts over any OpenAI-compatible or Gemini REST endpoint configured by the user:
- **Google AI Studio:** `gemini-3.5-flash-lite`, `gemini-3.5-flash`, `gemini-3.5-pro`, or latest model chosen from `/v1beta/models`.
- **NVIDIA NIM:** `nvidia/nemotron-3.5-super-vl` (or other reasoning/instruct models on `integrate.api.nvidia.com/v1/chat/completions`).

### 4.2 Trigger & Input Signals
- **Triggers:** Every `N = 25` new transcripts (configurable), weekly timer, or manual **"Run Auto-Learn"** button.
- **Signals analyzed (privacy-sanitized via `sanitize_title` / secret redaction):**
  1. Recent `history.jsonl` transcripts (last `N` entries since `learn_state.json.last_learned_ts`).
  2. **Explicit & Implicit User Corrections:**
     - Manual edits made via quick "Fix last transcript" UI.
     - On Android IME: `InputConnection` can optionally observe if the user immediately deletes & retypes a single word right after `commitText()` (high-precision supervised correction signal!).
  3. Recurring provider fallback / latency spikes (used to recommend tuning provider order or downloading offline Whisper).

### 4.3 3-Layer Safety Gate (Anti-Corruption Architecture)
Because autonomous dictionary mutation can introduce cascading false positives, every LLM proposal MUST pass 3 deterministic gates before activation:
1. **Lexical Safety Filter (`is_safe_correction_key`):** Rejects stopwords, numbers, single tokens `<4` chars, self-mappings, and overly generic Indonesian/English words.
2. **Formal Invariant Check:** Verifies non-cascading compatibility (no `A -> B` and `B -> C` chain conflicts) and idempotency against the existing rule table.
3. **User Governance Modes:**
   - **Review Inbox (Default, Recommended):** App shows a clean badge (*"Auto-Learn found 4 new terms & 2 fixes"*) with checkboxes `[Approve All] / [Pick] / [Dismiss]`.
   - **Auto-Apply + Undo Log (Power User):** Automatically applies high-confidence multi-occurrence rules (`count >= 2` or backed by user edit diff), writes a versioned snapshot to `learn_audit.jsonl`, and allows **1-click Rollback**.

---

## 5. Platform-Specific Implementation Strategy (Same Feel Everywhere)

| Capability | Linux (Current + Tauri) | Windows | macOS | Android IME |
|---|---|---|---|---|
| **Global Trigger** | X11 shortcut + Wayland (`evdev` / `xdg-desktop-portal` GlobalShortcuts) | `RegisterHotKey` / low-level hook | `CGEventTap` / Carbon HotKey | Native IME keyboard button (Tap or Hold-to-Talk) |
| **Recording HUD** | Floating pill overlay (waveform + elapsed timer + cancel) | Same Tauri transparent always-on-top pill | Same Tauri `NSPanel` non-activating pill | Inline waveform bar inside IME view |
| **Text Injection** | `xclip + xdotool` (X11) / `wl-copy + wtype/ydotool` (Wayland) | Clipboard + `SendInput(Ctrl+V)` | `NSPasteboard` + `CGEvent(Cmd+V)` | Direct `InputConnection.commitText()` (no clipboard clobber!) |
| **Active Context** | `xprop` / Wayland compositor + `PLANNER_RESPONSE` harvester | `GetForegroundWindow()` + UIA title | `NSWorkspace.frontmostApplication` | `EditorInfo.packageName` + `hintText` + `inputType` |
| **Offline Whisper** | `whisper.cpp` / `faster-whisper` (`int8`/`q5_1`) | `whisper.cpp` (CPU AVX2 / Vulkan) | `whisper.cpp` (Metal / Apple Silicon) | `whisper.cpp` JNI (`arm64-v8a` NEON) + downloadable GGML |

---

## 6. Recommended Incremental Build Phases

Rather than rewriting everything at once, evolve the working repo step by step while collecting longitudinal data at every stage:

- **Phase 1 — Data & Research Instrumentation (Active Now):**
  - Keep collecting real usage telemetry (`scripts/analyze_telemetry.py`) and hot-path benchmarks (`scripts/bench.py`).
  - Upgrade `learner.py` on Linux first: add **NVIDIA NIM (`Nemotron 3.5 Super VL`)** backend + **periodic auto-learn trigger** + **Review/Audit log**, so we measure its real precision/false-positive rate on our own 333+ transcripts before porting to Android/Desktop.
- **Phase 2 — Android APK v2 (Plug-and-Play Mobile):**
  - Upgrade existing `android/` project: add **NVIDIA NIM Whisper + NIM/Gemini Auto-Learn**, **4-step onboarding wizard** (with clean public glossary presets), **Model Discovery**, and **optional downloadable `whisper.cpp` GGML (Tiny/Base/Small)** via `arm64-v8a` JNI.
- **Phase 3 — Cross-Platform Desktop Shell (Tauri v2):**
  - Wrap the proven core logic (Rust port of `TextCleaner` + `Router` + `Context` + `Learner`, ~10–15 MB installer) with a **minimal floating recording pill HUD**, settings UI, review inbox for Auto-Learn, and OS adapters for **Linux (X11+Wayland), Windows, and macOS**.
- **Phase 4 — Formal Evaluation & Paper (SINTA 3 → Scopus Q3):**
  - Freeze an open-source release + run `eval_harness.py` on labeled multi-speaker clips + compile verified metrics from `RESEARCH_NOTES.md` directly into the manuscript.
