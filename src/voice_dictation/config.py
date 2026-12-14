"""Configuration, glossary, and secure credential resolution for voice-dictation."""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_DIR = Path.home() / ".config" / "voice-dictation"
DEFAULT_STATE_DIR = Path.home() / ".local" / "state" / "voice-dictation"
DEFAULT_HERMES_ENV = Path.home() / ".hermes" / ".env"

DEFAULT_CONFIG: dict[str, Any] = {
    "provider_chain": ["gemini", "nvidia-whisper", "local-whisper"],
    "gemini": {
        "model": "gemini-3.5-transcribe",
        "transcribe_model": "gemini-3.5-flash-lite",
        "mode": "natural_clean",
        "timeout_sec": 45,
    },
    "nvidia_whisper": {
        "grpc_target": "grpc.nvcf.nvidia.com:443",
        "function_id": "b702f636-f60c-4a3d-a6f4-f3568c13bd7d",
        "language": "id",
        "timeout_sec": 60,
    },
    "nvidia": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        "enable_thinking": False,
        "timeout_sec": 25,
    },
    "openai_whisper": {
        "base_url": "",
        "model": "whisper-large-v3-turbo",
        "language": "",
        "timeout_sec": 20,
    },
    "local_whisper": {
        "python_bin": str(Path.home() / ".hermes" / "hermes-agent" / "venv" / "bin" / "python"),
        "model_dir": str(Path.home() / "models" / "faster-whisper-base"),
        "compute_type": "int8",
        "cpu_threads": 4,
        "timeout_sec": 60,
    },
    "recorder": {
        "sample_rate": 16000,
        "channels": 1,
        "max_duration_sec": 300,
        "min_duration_sec": 0.4,
    },
    "injector": {
        "auto_paste": True,
        "restore_clipboard": False,
        "paste_delay_ms": 80,
        "notify": True,
        "sound_feedback": True,
    },
    "context": {
        "enabled": True,
        "use_active_window": True,
        "harvest_workspaces": True,
        "harvest_sessions": True,
        "cache_ttl_sec": 120,
        "max_dynamic_terms": 30,
        "workspace_roots": [
            str(Path.home() / "Projects"),
            str(Path.home() / "hermes-default-workspace"),
            str(Path.home() / "Forged Lavente" / "03_WIKI" / "projects"),
        ],
    },
    "vision": {
        "enabled": True,
        "model": "gemini-3.5-flash-lite",
        "max_width": 1024,
        "jpeg_quality": 6,
        "extra_sensitive_patterns": [],
    },
}

DEFAULT_GLOSSARY: list[str] = [
    "Hermes",
    "AGY",
    "Antigravity",
    "NeuralKats",
    "Forged Lavente",
    "Forged Mind OS",
    "ThinkPad",
    "Supabase",
    "Playwright",
    "GitHub",
    "API",
    "Docker",
    "Three.js",
    "HyperFrames",
]

_KEYRING_SNIPPET = (
    "import sys, secretstorage; "
    "bus = secretstorage.dbus_init(); "
    "items = list(secretstorage.search_items(bus, {'service': 'gemini-api', 'username': 'api-key'})); "
    "sys.exit(1) if len(items) != 1 or items[0].is_locked() else sys.stdout.buffer.write(items[0].get_secret())"
)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(config_dir: Path | None = None) -> dict[str, Any]:
    """Load config.json, bootstrapping defaults if absent and deep-merging user overrides."""
    target_dir = config_dir or DEFAULT_CONFIG_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = target_dir / "config.json"

    if not cfg_path.exists():
        cfg_path.write_text(json.dumps(DEFAULT_CONFIG, indent=2) + "\n", encoding="utf-8")
        return copy.deepcopy(DEFAULT_CONFIG)

    user_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(user_cfg, dict):
        return copy.deepcopy(DEFAULT_CONFIG)
    return _deep_merge(DEFAULT_CONFIG, user_cfg)


def load_glossary(config_dir: Path | None = None) -> list[str]:
    """Load personal vocabulary terms from glossary.txt, bootstrapping defaults if absent."""
    target_dir = config_dir or DEFAULT_CONFIG_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    glossary_path = target_dir / "glossary.txt"

    if not glossary_path.exists():
        header = "# Personal vocabulary terms (one per line). Lines starting with # are ignored.\n"
        glossary_path.write_text(header + "\n".join(DEFAULT_GLOSSARY) + "\n", encoding="utf-8")
        return list(DEFAULT_GLOSSARY)

    terms: list[str] = []
    for raw_line in glossary_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#"):
            terms.append(line)
    return terms


def add_glossary_term(term: str, config_dir: Path | None = None) -> bool:
    """Append a new term to glossary.txt if not already present (case-insensitive)."""
    cleaned = term.strip()
    if not cleaned:
        return False
    existing = load_glossary(config_dir=config_dir)
    if any(t.lower() == cleaned.lower() for t in existing):
        return False
    target_dir = config_dir or DEFAULT_CONFIG_DIR
    glossary_path = target_dir / "glossary.txt"
    current = glossary_path.read_text(encoding="utf-8")
    prefix = "" if (not current or current.endswith("\n")) else "\n"
    glossary_path.write_text(current + prefix + cleaned + "\n", encoding="utf-8")
    return True


def load_corrections(config_dir: Path | None = None) -> dict[str, str]:
    """Load deterministic post-transcription replacement map from corrections.json."""
    target_dir = config_dir or DEFAULT_CONFIG_DIR
    corr_path = target_dir / "corrections.json"
    if not corr_path.is_file():
        return {}
    try:
        raw = json.loads(corr_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    result: dict[str, str] = {}
    for k, v in raw.items():
        ks = str(k).strip()
        vs = str(v).strip()
        if ks and vs:
            result[ks] = vs
    return result


def save_correction(wrong: str, right: str, config_dir: Path | None = None) -> dict[str, str]:
    """Save a wrong -> right correction to corrections.json and add right to glossary.txt."""
    w = wrong.strip()
    r = right.strip()
    if not w or not r:
        raise ValueError("Both wrong and right terms must be non-empty")
    target_dir = config_dir or DEFAULT_CONFIG_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    corrections = load_corrections(config_dir=target_dir)
    # Remove any existing key matching case-insensitively to avoid stale duplicates.
    for existing_key in [k for k in corrections if k.lower() == w.lower()]:
        del corrections[existing_key]
    corrections[w] = r
    corr_path = target_dir / "corrections.json"
    corr_path.write_text(
        json.dumps(dict(sorted(corrections.items(), key=lambda kv: kv[0].lower())), indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    add_glossary_term(r, config_dir=target_dir)
    return corrections


def apply_corrections(text: str, corrections: dict[str, str] | None) -> str:
    """Apply case-insensitive word-boundary corrections, longest phrase first."""
    if not text or not corrections:
        return text
    updated = text
    for wrong, right in sorted(corrections.items(), key=lambda kv: len(kv[0]), reverse=True):
        if not wrong:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(wrong)}(?!\w)", flags=re.IGNORECASE)
        updated = pattern.sub(lambda _m, repl=right: repl, updated)
    return updated


def _parse_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    return values


def _read_gemini_keyring() -> str | None:
    """Read the unlocked gemini-api key from Linux desktop keyring via private pipe."""
    try:
        res = subprocess.run(
            ["/usr/bin/python3", "-c", _KEYRING_SNIPPET],
            capture_output=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return None
    if res.returncode != 0:
        return None
    secret = res.stdout.decode("utf-8", errors="ignore").strip()
    if not secret or "\n" in secret:
        return None
    return secret


def resolve_api_key(
    provider: str,
    config_dir: Path | None = None,
    hermes_env: Path | None = None,
) -> str | None:
    """Resolve provider API key from env -> local .env -> keyring/hermes .env fallback."""
    target_dir = config_dir or DEFAULT_CONFIG_DIR
    local_env = _parse_dotenv(target_dir / ".env")
    fallback_hermes = hermes_env or DEFAULT_HERMES_ENV

    if provider == "gemini":
        for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            val = os.environ.get(var) or local_env.get(var)
            if val:
                return val.strip()
        return _read_gemini_keyring()

    if provider in ("nvidia", "nvidia-whisper"):
        val = os.environ.get("NVIDIA_API_KEY") or local_env.get("NVIDIA_API_KEY")
        if val:
            return val.strip()
        hermes_vals = _parse_dotenv(fallback_hermes)
        return hermes_vals.get("NVIDIA_API_KEY") or None

    if provider == "openai-whisper":
        for var in ("OPENAI_WHISPER_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"):
            val = os.environ.get(var) or local_env.get(var)
            if val:
                return val.strip()
        return None

    return None
