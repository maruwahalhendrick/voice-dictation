# Voice Dictation — Empirical Research Notes & Evidence Log

> **Document Status:** Living Research Note (pre-manuscript evidence collection)  
> **Repository:** `/home/marwhal/Projects/voice-dictation`  
> **Observation Window:** `2026-12-13` to `2026-12-28` (`N = 333` real-world Indonesian–English code-switching dictations, `170.46` minutes of audio)  
> **Reference Hardware:** Lenovo ThinkPad Edge E430 (Intel Core i5-2520M, 5.6 GiB RAM, Linux Mint 22.1 Cinnamon X11) + Android Voice-Only IME (`45 KB` APK, zero Gradle, API 24–35)

---

## 1. Research Motivation & Problem Statement

Modern commercial AI dictation suites (e.g., Wispr Flow) rely on heavy desktop runtimes (Electron) and cloud-only real-time LLM rewriting pipelines optimized primarily for monolingual English. In daily Indonesian–English technical code-switching workflows (*"cek repo ARTEX pakai Pi harness di Google Colab untuk fine-tuning LFM3 1.7B"*), three systematic failure modes emerge:

1. **Out-of-Vocabulary (OOV) & Code-Switch Phonetic Drift:** Proper nouns, local names, and technical terms are phonetically mangled into high-frequency Indonesian/English words (`"billion parameter"` → `"pilihan parameter"`, `"Edlink gua"` → `"at Lingua"`, `"fine-tuning"` → `"fan tuning"`, `"recursive"` → `"di kursif"`).
2. **Real-Time LLM Post-Editing Hallucination & Latency Overhead:** Running a second LLM rewrite pass on every utterance introduces `+1.2–6.0s` overhead and triggers silent entity substitution/deletion.
3. **Tail-Latency Stalls & Resource Exhaustion on Legacy Hardware:** Unbounded HTTP retries and slow CPU Whisper fallback freeze interactive dictation workflows on memory-constrained laptops.

---

## 2. Longitudinal Field Telemetry (`N = 333`)

Generated reproducibly via [`scripts/analyze_telemetry.py`](../../scripts/analyze_telemetry.py) against `~/.local/state/voice-dictation/history.jsonl`.

### 2.1 Overall vs. Pre/Post Fail-Fast Timeout & Circuit Breaker

Cutoff: Entry `#249` (immediately following commit `1bf1ca4`: granular `httpx.Timeout`, adaptive WAV read timeout `15–45s`, zero retry on `TimeoutException`, 5-min timeout / 20-min HTTP-429 circuit breaker, and `20s` `nvidia-whisper` cap).

| Cohort | N | Audio (min) | Median Audio (s) | P50 Lat (s) | P90 Lat (s) | P95 Lat (s) | P99 Lat (s) | Max Lat (s) | Median RTF | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All sessions (`#1–#333`) | 333 | 170.46 | 20.54 | 2.85 | 8.52 | 12.07 | 27.67 | 172.16 | 0.139 | 39 |
| Pre fail-fast (`#1–#248`) | 248 | 129.12 | 20.62 | 2.94 | 10.22 | 12.62 | 30.07 | 172.16 | 0.141 | 21 |
| **Post fail-fast (`#249–#333`)** | **85** | **41.33** | **19.76** | **2.53** | **5.44** | **6.80** | **11.09** | **11.54** | **0.131** | **18** |

**Key quantitative observations:**
- **Tail-latency reduction:** P95 latency dropped **46.1%** (`12.62s → 6.80s`), P99 dropped **63.1%** (`30.07s → 11.09s`), and worst-case hang dropped **93.3%** (`172.16s → 11.54s`).
- **Throughput:** Post-fix median Real-Time Factor (**RTF**) is **`0.131`** (~7.6× faster than real-time) on a 2012-era laptop.
- **Deterministic post-processing activity:** In the post-fix cohort (`#249–#333`, with LLM cleanup disabled), the `<1 ms` deterministic filler/stutter cleaner + O(N) correction engine modified **31.8%** (`27/85`) of raw transcripts without invoking any secondary LLM call.
- **Fallback resilience:** Even with **18 rate-limit/transient fallbacks** during `#249–#333`, `100%` were absorbed seamlessly by `gemini-3.5-flash-lite` (zero fall-through to slow CPU `local-whisper`), keeping max end-to-end latency at `11.54s`.

### 2.2 Provider Distribution (`#1–#333`)

| Provider / Model | Sessions | Share | Role |
|---|---:|---:|---|
| `gemini/gemini-3.5-transcribe` | 241 | 72.4% | Primary cloud ASR |
| `gemini/gemini-3.5-flash-lite` | 82 | 24.6% | Fast secondary cloud fallback (429/timeout circuit breaker) |
| `nvidia-whisper/openai/whisper-large-v3 (id)` | 9 | 2.7% | Secondary vendor gRPC fallback |
| `local-whisper/faster-whisper-base` | 1 | 0.3% | Offline CPU emergency tier (`int8`, 4 threads) |

---

## 3. Five Documented Empirical Findings (Field Case Studies)

Each finding below was discovered during live longitudinal usage, reproduced, mitigated in code, and locked with regression tests.

### Finding 1 — Real-Time LLM Post-Editing Causes Entity Corruption on Code-Switching
- **Evidence:** During the LLM cleanup trial (`cleanup_used_count = 11`, median added latency `+1.22s`, max `+1.44s` in logged pass, up to `+6s` earlier), the secondary LLM silently corrupted valid domain entities:
  - Entry `#175`: deleted entity prefix `"CV"` from `"CV HMW Stuff"`.
  - Entry `#186`: substituted `"NVIDIA Nemotron 3.5 Super VL"` with `"NVIDIA NIM"` because `"NVIDIA NIM"` appeared in the glossary prompt.
- **Mitigation (commit `f140175`):** Disabled real-time LLM cleanup by default (`cleanup.enabled = False`), removed glossary injection from the cleanup prompt, added numeric-version preservation guards, and shifted cleaning to a deterministic single-pass O(N) pipeline (`clean_transcript_text()` + `apply_corrections()`).
- **Architectural Implication:** Use LLMs **asynchronously and periodically** for *offline vocabulary learning & rule proposal* (human-reviewed or safety-gated), **not** as an inline real-time rewriter on every utterance.

### Finding 2 — Unbounded Glossary Prompt Bloat Induces Spoken-Noun Omission
- **Evidence:** Injecting ~94 static glossary terms combined with aggressive `"strictly REMOVE hesitation fillers"` instructions + synthetic few-shot examples caused `gemini-3.5-transcribe` to omit real spoken nouns on longer clips (`#197`, `#200`).
- **Mitigation (commit `f140175`):** Rewrote `build_prompt()` to prioritize faithful transcription and capped prompt glossary injection to **`max_prompt_terms = 28`** using a strict priority queue: `active_window_terms → CORE_GLOSSARY (21) → dynamic_session_terms → static_glossary`.

### Finding 3 — Self-Referential ASR Error Amplification via Context Harvesting
- **Evidence:** In `src/voice_dictation/context.py`, `harvest_session_terms()` previously read `USER_INPUT` from recent CLI chat logs while looking for a non-existent `"response"` key on `PLANNER_RESPONSE` (actual schema key: `"content"`). Consequently:
  1. `0` AI responses were ever harvested.
  2. Raw ASR mishearings typed/pasted by the user (`"Karsia"`, `"Kaktus"`, `"Collab"`, `"Fokus"`, `"Sobat"`, `"Lang"` from `#290`) were harvested back into `context_cache.json` and **re-injected into subsequent ASR prompts**, creating a self-reinforcing typo loop.
  3. Stale workspace folder names (`AKMAL`, `Cua`, `Qwen35`, `Prospera`) preceded session terms and consumed 5 of the 7 remaining dynamic prompt slots.
- **Mitigation (commit `aed44fe`):** Switched session harvesting strictly to `PLANNER_RESPONSE["content"]` (`min_count=2`, 64 KB tail), excluded `USER_INPUT` completely, and prioritized live session terms ahead of workspace folder names.

### Finding 4 — Stacked HTTP Timeouts Create Multi-Minute Tail Hangs
- **Evidence:** Entry `#246` (`26.16s` audio) stalled for **`172.161s`** because a scalar `httpx` timeout (`45s`) applied independently per connection phase and retried on `TimeoutException`, followed by `#247` falling into CPU `faster-whisper-base` (`171% CPU`, `480 MB RAM`, `29.61s` for `1.71s` audio).
- **Mitigation (commit `1bf1ca4`):** Granular `httpx.Timeout(connect=5s, write=10s, pool=5s, read=adaptive_wav)` where `read = clamp(15s, max_timeout, 0.5 * est_audio_sec + 12s)`, immediate fail-fast without retry on `TimeoutException`, 5-minute cooldown circuit breaker on timeout, and `20s` cap on `nvidia-whisper`.

### Finding 5 — Formal Invariant Verification & Sub-Millisecond Hot-Path Overhead
- **Micro-benchmarks** (`scripts/bench.py` on ThinkPad E430, Intel i5-2520M):

| Hot-Path Operation | Median Latency | Complexity / Notes |
|---|---:|---|
| `apply_corrections` (200 rules, 5.5 KB text) | **0.604 ms** | Single-pass hybrid compiled regex + O(1) dict |
| `read_history` (tail 20 of 40,000 JSONL rows) | **0.162 ms** | Reverse 8 KB chunked seek, O(limit) |
| NVIDIA Riva protobuf encode + decode (163 KB PCM) | **0.328 ms** | Hand-rolled zero-dependency wire codec |
| Context harvester (250 dirs + 200-sentence text + redaction) | **11.982 ms** | Cached (`TTL = 120s`) |
| CLI cold-start import (`voice-dictate`) | **106.472 ms** | System Python 3, zero heavy startup imports |

- **Verification Suite:** `105` automated Python tests passing (`pytest`), including Hypothesis property-based tests (`tests/test_properties.py`) and Z3 SMT solver formal proofs (`tests/test_formal_invariants.py`) guaranteeing non-cascading substitutions, filler-cleaner idempotency, and API-key/URL secret redaction, plus `25` JVM unit tests for the `45 KB` Android IME (`apksigner` v2+v3 verified).

---

## 4. Open Data Gaps Before Writing a Formal Paper (SINTA 3 / Scopus Q3)

To transition from Research Notes to a publishable manuscript later without rushing:
1. **Labeled Evaluation Corpus (Ground Truth):** Save paired `(audio.wav, ground_truth.txt, context_meta)` clips (target `60–100` clips for SINTA 3, `200–500` clips across `5+` speakers for Scopus Q3) covering 4 strata: coding/CLI, academic/Indonesian formal, casual filler-heavy speech, and OOV technical terms.
2. **Controlled 5-Arm Ablation Script (`scripts/eval_harness.py`):** Run `Local Whisper` vs `Gemini Raw` vs `Full Glossary (90+)` vs `Inline LLM Cleanup` vs `Proposed System` on the exact same audio set to compute **WER, CER, TER (Term Error Rate), Entity-Corruption Rate, and Wilcoxon signed-rank p-values**.
3. **Implicit Edit Telemetry:** Log user post-paste corrections ("Fix last transcript" / manual diff) to build both ground-truth eval pairs and high-precision training signals for periodic auto-learning.
4. **Cross-Platform & Usability Data:** Collect memory/CPU profiles and optional SUS (`n ≥ 10`) ratings once the plug-and-play desktop/Android builds are tested by external users.
