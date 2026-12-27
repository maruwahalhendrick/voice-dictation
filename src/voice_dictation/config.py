"""Configuration, glossary, O(N) single-pass corrections, and secure credential resolution."""

from __future__ import annotations

import copy, functools, json, os, re, subprocess
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_DIR = Path.home() / ".config/voice-dictation"
DEFAULT_STATE_DIR = Path.home() / ".local/state/voice-dictation"
DEFAULT_HERMES_ENV = Path.home() / ".hermes/.env"

DEFAULT_CONFIG: dict[str, Any] = {
    "provider_chain": ["gemini", "nvidia-whisper", "local-whisper"],
    "gemini": {"model": "gemini-3.5-transcribe", "transcribe_model": "gemini-3.5-flash-lite", "mode": "natural_clean", "timeout_sec": 45},
    "nvidia_whisper": {"grpc_target": "grpc.nvcf.nvidia.com:443", "function_id": "b702f636-f60c-4a3d-a6f4-f3568c13bd7d", "language": "id", "timeout_sec": 20},
    "nvidia": {"base_url": "https://integrate.api.nvidia.com/v1", "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", "enable_thinking": False, "timeout_sec": 25},
    "openai_whisper": {"base_url": "", "model": "whisper-large-v3-turbo", "language": "", "timeout_sec": 20},
    "local_whisper": {"python_bin": str(Path.home() / ".hermes/hermes-agent/venv/bin/python"), "model_dir": str(Path.home() / "models/faster-whisper-base"), "compute_type": "int8", "cpu_threads": 4, "timeout_sec": 60},
    "recorder": {"sample_rate": 16000, "channels": 1, "max_duration_sec": 300, "min_duration_sec": 0.4},
    "injector": {"auto_paste": True, "restore_clipboard": False, "paste_delay_ms": 80, "notify": True, "sound_feedback": True},
    "context": {
        "enabled": True, "use_active_window": True, "harvest_workspaces": True, "harvest_sessions": True,
        "cache_ttl_sec": 120, "max_dynamic_terms": 12, "max_prompt_terms": 28,
        "workspace_roots": [str(Path.home() / p) for p in ("Projects", "hermes-default-workspace", "Forged Lavente/03_WIKI/projects")],
    },
    "cleanup": {"enabled": False, "model": "gemini-3.5-flash-lite", "min_words": 24, "timeout_sec": 8},
    "vision": {"enabled": True, "model": "gemini-3.5-flash-lite", "max_width": 1024, "jpeg_quality": 6, "extra_sensitive_patterns": []},
}

DEFAULT_GLOSSARY: list[str] = [
    "Hermes", "AGY", "Antigravity", "NeuralKats", "Forged Lavente", "Forged Mind OS",
    "ThinkPad", "Supabase", "Playwright", "GitHub", "API", "Docker", "Three.js", "HyperFrames",
    "LLM", "Freebuff", "Katsyaa", "Fashionia", "Nicole", "Axel", "Kak Tata", "Edlink",
    "Pi CLI", "LifeOS", "Second Brain", "Granola", "Wispr Flow", "Nemotron", "120B",
    "Nemotron 3.5 Super 120B", "NVIDIA NIM", "SPA HTML", "Ngrok", "XAMPP", "MariaDB", "Postgres",
    "abel-TI23", "Maruwahal Hendrick", "HMW Stuff", "Lynk.id", "Biznet Gio", "sysctl", "README",
    "DDL", "DML", "tool calling", "model picker", "Naufal", "SCP", "STT", "auto-learn", "glosarium",
    "refusal", "auxiliary model", "Gateway Telegram", "Ibu Moneyta", "Antigravity CLI",
    "Cloudflare", "Canva", "Nano Banana", "9router", "Google Flow", "CV HMW Stuff", "BSL",
    "Nemotron 3.5 Super VL", "Pi harness", "smart ingest",
    "LFM3", "LFM3 1.7B", "indexer", "deep dive", "recursive",
    "Retrieval-Augmented Generation", "RAG", "Colab", "Colab MCP", "billion parameter",
    "OMP", "Kaggle", "OpenRouter", "Cerebras", "Groq",
    "SINTA", "Scopus", "PKL", "NIDN", "Decepticon", "Cactus",
    "Latveria", "ARTEX", "Venice.ai", "Pi-Tek",
]

CORE_GLOSSARY: tuple[str, ...] = (
    "Hermes", "AGY", "Antigravity", "NeuralKats", "Forged Lavente", "ThinkPad",
    "Supabase", "GitHub", "Pi CLI", "Pi harness", "LifeOS", "Second Brain", "Nemotron",
    "Nemotron 3.5 Super VL", "NVIDIA NIM", "9router", "HMW Stuff", "BSL", "Edlink",
    "Maruwahal Hendrick", "LFM3",
)

DEFAULT_CORRECTIONS: dict[str, str] = {
    "@link": "Edlink",
    "3,5 pl": "3.5 Super VL",
    "3.5 pl": "3.5 Super VL",
    "alat m3": "LFM3",
    "alat m3 1,7p": "LFM3 1.7B",
    "alat m3 1.7p": "LFM3 1.7B",
    "alm 3": "LFM3",
    "alm3": "LFM3",
    "anti gravity": "Antigravity",
    "anti-graph": "Antigravity",
    "anti-gravity": "Antigravity",
    "artex": "ARTEX",
    "at lingua": "Edlink gua",
    "atling": "Edlink",
    "auto loan": "auto-learn",
    "auxilary": "auxiliary",
    "abelti23": "abel-TI23",
    "bagian redmi": "bagian README",
    "buat in key ar-nya": "buatin QR-nya",
    "chat gpt": "ChatGPT",
    "collab mcp": "Colab MCP",
    "cv hmw staff": "CV HMW Stuff",
    "cv hmw.stuff": "CV HMW Stuff",
    "cv hw staff": "CV HMW Stuff",
    "cvhmw.stuff": "CV HMW Stuff",
    "deep-tech berita harian": "deep dive berita harian",
    "dengan novel": "dengan Naufal",
    "dexer": "indexer",
    "di kursif": "recursive",
    "di novel": "di Naufal",
    "di redmi": "di README",
    "dikteasi": "diktasi",
    "dikursif": "recursive",
    "dldml": "DDL, DML",
    "fan tuning": "fine-tuning",
    "fashionesia": "Fashionia",
    "fasionia": "Fashionia",
    "file redmi": "file README",
    "finnish.ai": "Venice.ai",
    "free buff": "Freebuff",
    "freebuf": "Freebuff",
    "freepbx desktop": "Freebuff desktop",
    "gateway teleran": "Gateway Telegram",
    "golossariumnya": "glosariumnya",
    "google collab": "Google Colab",
    "groq atau whisper flow": "Granola atau Wispr Flow",
    "groq atau wispr flow": "Granola atau Wispr Flow",
    "halo fred": "Halo, bre",
    "halo, fred": "Halo, bre",
    "harness b": "harness Pi",
    "hendryk": "Hendrick",
    "hermas": "Hermes",
    "hmw staff": "HMW Stuff",
    "hmw.staff": "HMW Stuff",
    "hmw.stuff": "HMW Stuff",
    "hw staff": "HMW Stuff",
    "ibu mona ita": "Ibu Moneyta",
    "ibu moneita": "Ibu Moneyta",
    "ibu moneta": "Ibu Moneyta",
    "kacie": "Katsyaa",
    "kacie ya": "Katsyaa",
    "kael'thas": "Edlink",
    "kaktus needle": "Cactus Needle",
    "kapersky": "Katsyaa",
    "karsia": "Katsyaa",
    "kaspersky desktop": "Katsyaa Desktop",
    "kasih gua part untuk": "kasih gua path untuk",
    "kata excel": "Kata Axel",
    "kata teh": "Kak Tata",
    "katata": "Kak Tata",
    "key ar": "QR",
    "key ar-nya": "QR-nya",
    "lap feri": "Latveria",
    "lfm 3": "LFM3",
    "link tree": "Lynk.id",
    "linktree": "Lynk.id",
    "live os": "LifeOS",
    "mac down": "Markdown",
    "mah hall": "Maruwahal",
    "marwah hall": "Maruwahal",
    "marwah hall hendrik": "Maruwahal Hendrick",
    "marwah hall hendryk": "Maruwahal Hendrick",
    "marwahlaendrik": "Maruwahal Hendrick",
    "model speaker": "model picker",
    "model speakernya": "model pickernya",
    "moneita": "Moneyta",
    "nano banana": "Nano Banana",
    "nano banananya": "Nano Banana-nya",
    "ngikutin novel": "ngikutin Naufal",
    "nicol": "Nicole",
    "nighthawk router": "9router",
    "nighthawk routernya": "9routernya",
    "nine router": "9router",
    "nine routernya": "9routernya",
    "nemotron transcribe": "Nemotron Transcribe",
    "noval": "Naufal",
    "nvidia pl": "NVIDIA Nemotron 3.5 Super VL",
    "nvganim": "NVIDIA NIM",
    "p harness": "Pi harness",
    "p-harness": "Pi harness",
    "p atau omp": "Pi atau OMP",
    "pak haji kakakmu": "Kalau kamu",
    "pakai tie": "pakai Pi",
    "pcli": "Pi CLI",
    "pemakaian traktir": "pemakaian terakhir",
    "piharmas": "Pi harness",
    "piharnas": "Pi harness",
    "pilihan parameter": "billion parameter",
    "pilihan parameternya": "billion parameternya",
    "pro tolong": "Bro, tolong",
    "punya novel": "punya Naufal",
    "psl": "BSL",
    "ram picketway": "RAM Pi Gateway",
    "repoya": "reponya",
    "retrieval augmented crap": "Retrieval-Augmented Generation",
    "review show": "refusal",
    "second brand": "Second Brain",
    "sesi p": "sesi Pi",
    "si b": "si Pi",
    "sini call": "si Nicole",
    "sinikolnya": "si Nicole-nya",
    "smart english": "smart ingest",
    "smart inges": "smart ingest",
    "smart ingges": "smart ingest",
    "sphtml": "SPA HTML",
    "system cl tuh ctl": "sysctl",
    "tanggapan layar": "tangkapan layar",
    "telegram btech": "Telegram Pi-Tek",
    "toll calling": "tool calling",
    "trafik email": "draft email",
    "untuk kata-kata sendiri": "untuk Kak Tata sendiri",
    "whisper flow": "Wispr Flow",
    "yang novel": "yang Naufal",
}

_KEYRING_SNIPPET = (
    "import sys, secretstorage; bus = secretstorage.dbus_init(); "
    "items = list(secretstorage.search_items(bus, {'service': 'gemini-api', 'username': 'api-key'})); "
    "sys.exit(1) if len(items) != 1 or items[0].is_locked() else sys.stdout.buffer.write(items[0].get_secret())"
)
_PROVIDER_ENV_VARS = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "nvidia": ("NVIDIA_API_KEY",),
    "nvidia-whisper": ("NVIDIA_API_KEY",),
    "openai-whisper": ("OPENAI_WHISPER_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"),
}
_WORD_ONLY_RE = re.compile(r"\w+")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        merged[k] = _deep_merge(merged[k], v) if isinstance(v, dict) and isinstance(merged.get(k), dict) else copy.deepcopy(v)
    return merged


def load_config(config_dir: Path | None = None) -> dict[str, Any]:
    target = config_dir or DEFAULT_CONFIG_DIR
    target.mkdir(parents=True, exist_ok=True)
    path = target / "config.json"
    if not path.exists():
        path.write_text(json.dumps(DEFAULT_CONFIG, indent=2) + "\n", encoding="utf-8")
        return copy.deepcopy(DEFAULT_CONFIG)
    raw = json.loads(path.read_text(encoding="utf-8"))
    return _deep_merge(DEFAULT_CONFIG, raw) if isinstance(raw, dict) else copy.deepcopy(DEFAULT_CONFIG)


def load_glossary(config_dir: Path | None = None) -> list[str]:
    target = config_dir or DEFAULT_CONFIG_DIR
    target.mkdir(parents=True, exist_ok=True)
    path = target / "glossary.txt"
    if not path.exists():
        path.write_text("# Personal vocabulary terms (one per line). Lines starting with # are ignored.\n" + "\n".join(DEFAULT_GLOSSARY) + "\n", encoding="utf-8")
        return list(DEFAULT_GLOSSARY)
    return [ln for raw in path.read_text(encoding="utf-8").splitlines() if (ln := raw.strip()) and not ln.startswith("#")]


def add_glossary_term(term: str, config_dir: Path | None = None) -> bool:
    cleaned = term.strip()
    if not cleaned or any(t.lower() == cleaned.lower() for t in load_glossary(config_dir=config_dir)):
        return False
    path = (config_dir or DEFAULT_CONFIG_DIR) / "glossary.txt"
    cur = path.read_text(encoding="utf-8")
    path.write_text(cur + ("" if not cur or cur.endswith("\n") else "\n") + cleaned + "\n", encoding="utf-8")
    return True


def load_corrections(config_dir: Path | None = None) -> dict[str, str]:
    path = (config_dir or DEFAULT_CONFIG_DIR) / "corrections.json"
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {ks: vs for k, v in raw.items() if (ks := str(k).strip()) and (vs := str(v).strip())} if isinstance(raw, dict) else {}


def save_correction(wrong: str, right: str, config_dir: Path | None = None) -> dict[str, str]:
    w, r = wrong.strip(), right.strip()
    if not w or not r:
        raise ValueError("Both wrong and right terms must be non-empty")
    target = config_dir or DEFAULT_CONFIG_DIR
    target.mkdir(parents=True, exist_ok=True)
    corrs = {k: v for k, v in load_corrections(config_dir=target).items() if k.lower() != w.lower()}
    corrs[w] = r
    ordered = dict(sorted(corrs.items(), key=lambda kv: kv[0].lower()))
    (target / "corrections.json").write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    add_glossary_term(r, config_dir=target)
    return ordered


def sync_defaults(config_dir: Path | None = None) -> tuple[list[str], list[tuple[str, str]]]:
    """Merge missing DEFAULT_GLOSSARY terms and DEFAULT_CORRECTIONS rules without overwriting user entries."""
    target = config_dir or DEFAULT_CONFIG_DIR
    target.mkdir(parents=True, exist_ok=True)
    added_terms = [t for t in DEFAULT_GLOSSARY if add_glossary_term(t, config_dir=target)]
    corrs = load_corrections(config_dir=target)
    existing_low = {k.lower() for k in corrs}
    added_corrs: list[tuple[str, str]] = []
    for wrong, right in DEFAULT_CORRECTIONS.items():
        if wrong.lower() not in existing_low:
            corrs[wrong] = right
            existing_low.add(wrong.lower())
            added_corrs.append((wrong, right))
    if added_corrs:
        ordered = dict(sorted(corrs.items(), key=lambda kv: kv[0].lower()))
        (target / "corrections.json").write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return added_terms, added_corrs


@functools.lru_cache(maxsize=64)
def _compile_corrections(items: tuple[tuple[str, str], ...]) -> tuple[re.Pattern[str], dict[str, str]]:
    """Compile O(N) hybrid matcher: multi-word/punct phrases first, single words via O(1) dict."""
    lookup: dict[str, str] = {}
    multi_alts: list[str] = []
    for wrong, right in sorted(items, key=lambda kv: (-len(kv[0]), kv[0].lower())):
        low = wrong.lower()
        if low in lookup:
            continue
        lookup[low] = right
        if not _WORD_ONLY_RE.fullmatch(wrong):
            multi_alts.append(re.escape(wrong))
    pat = re.compile(rf"(?<!\w)(?:{'|'.join(multi_alts)})(?!\w)|\w+", flags=re.IGNORECASE) if multi_alts else _WORD_ONLY_RE
    return pat, lookup


def apply_corrections(text: str, corrections: dict[str, str] | None) -> str:
    """Single-pass, non-cascading, O(N) case-insensitive word-boundary corrections."""
    if not text or not corrections:
        return text
    valid = tuple((k, v) for k, v in corrections.items() if k)
    if not valid:
        return text
    pat, lookup = _compile_corrections(valid)
    get = lookup.get
    return pat.sub(lambda m: get(m.group(0).lower(), m.group(0)), text)


def _parse_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        val = v.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        values[k.strip()] = val
    return values


def _read_gemini_keyring() -> str | None:
    try:
        res = subprocess.run(["/usr/bin/python3", "-c", _KEYRING_SNIPPET], capture_output=True, timeout=5, check=False)
    except Exception:
        return None
    secret = res.stdout.decode("utf-8", errors="ignore").strip() if res.returncode == 0 else ""
    return secret if secret and "\n" not in secret else None


def resolve_api_key(provider: str, config_dir: Path | None = None, hermes_env: Path | None = None) -> str | None:
    env_vars = _PROVIDER_ENV_VARS.get(provider)
    if not env_vars:
        return None
    local_env = _parse_dotenv((config_dir or DEFAULT_CONFIG_DIR) / ".env")
    for var in env_vars:
        if val := (os.environ.get(var) or local_env.get(var)):
            return val.strip()
    if provider == "gemini":
        return _read_gemini_keyring()
    return (_parse_dotenv(hermes_env or DEFAULT_HERMES_ENV).get("NVIDIA_API_KEY") or None) if provider in ("nvidia", "nvidia-whisper") else None
