"""Fast, privacy-safe dynamic context grabber for active window, workspace, and recent AI sessions."""

from __future__ import annotations

import collections
import dataclasses
import json
import os
import re
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable

from voice_dictation.config import DEFAULT_STATE_DIR
from voice_dictation.injector import parse_xprop_wm_class

DEFAULT_AGY_BRAIN_DIR = Path.home() / ".gemini" / "antigravity-cli" / "brain"
DEFAULT_HERMES_DB = Path.home() / ".hermes" / "state.db"

# Common English, Indonesian, and generic developer words that should NOT clutter the dynamic glossary.
_STOPWORDS: set[str] = {
    # Generic project/system words
    "app", "apps", "archive", "assets", "audit", "audits", "avatar", "backup", "base",
    "benchmark", "bin", "build", "cache", "check", "clean", "cleanup", "cli", "client",
    "code", "config", "core", "cron", "data", "debug", "default", "demo", "deploy",
    "desktop", "dev", "dictation", "dir", "doc", "docs", "document", "download", "downloads",
    "draft", "driven", "edge", "edit", "editor", "engine", "env", "error", "etc",
    "example", "experiment", "experiments", "export", "exports", "file", "files", "final",
    "fix", "folder", "frame", "frontend", "backend", "full", "general", "gif", "git",
    "google", "chrome", "brave", "firefox", "gnome", "terminal", "server", "bash", "zsh",
    "home", "html", "http", "https", "image", "images", "index", "info", "init", "input",
    "install", "inventory", "journal", "json", "key", "keys", "last", "legacy", "lib",
    "linux", "list", "live", "local", "log", "logs", "main", "master", "media", "meme",
    "mint", "misc", "mode", "model", "models", "module", "mozilla", "name", "new", "next",
    "node", "note", "notes", "old", "open", "opt", "osint", "out", "output", "outputs",
    "overlay", "package", "page", "part", "path", "pdf", "pixel", "plan", "plans", "plugin",
    "private", "prod", "profile", "project", "projects", "prompt", "prompts", "public",
    "puppet", "python", "readme", "release", "repair", "repo", "report", "reports",
    "research", "result", "results", "review", "root", "run", "runtime", "sample", "scam",
    "scene", "script", "scripts", "search", "secret", "secrets", "service", "session",
    "sessions", "setting", "settings", "setup", "share", "shell", "short", "shorts",
    "site", "skill", "skills", "source", "sources", "spec", "specs", "src", "start",
    "state", "status", "step", "steps", "storage", "studio", "style", "summary", "sync",
    "system", "tab", "task", "tasks", "temp", "template", "test", "tests", "text", "theme",
    "tmp", "todo", "tool", "tools", "tracer", "transcript", "trial", "type", "types",
    "untitled", "update", "user", "users", "usr", "util", "utils", "var", "version",
    "video", "view", "visual", "voice", "vscode", "web", "wiki", "window", "work",
    "workflow", "workspace", "yaml", "yml",
    # Common English words
    "about", "after", "all", "also", "and", "any", "are", "ask", "assistant", "back",
    "been", "before", "being", "best", "both", "but", "can", "change", "changes", "chat",
    "close", "code", "come", "command", "complete", "context", "continue", "copy", "could",
    "create", "current", "date", "day", "days", "delete", "detail", "details", "diff",
    "does", "done", "down", "each", "else", "end", "even", "every", "find", "first",
    "for", "from", "get", "give", "good", "great", "group", "guide", "had", "has", "have",
    "help", "here", "high", "how", "into", "issue", "issues", "item", "items", "just",
    "keep", "know", "large", "later", "less", "let", "like", "line", "lines", "load",
    "long", "look", "made", "make", "many", "may", "message", "messages", "might", "more",
    "most", "move", "much", "must", "need", "needs", "never", "nice", "none", "not", "now",
    "number", "off", "once", "one", "only", "option", "order", "other", "our", "over",
    "own", "pass", "paste", "please", "point", "post", "print", "problem", "process",
    "push", "put", "query", "quick", "read", "ready", "real", "recent", "record", "remove",
    "reply", "request", "reset", "response", "retry", "return", "right", "rule", "rules",
    "safe", "same", "save", "screen", "see", "select", "send", "set", "should", "show",
    "side", "simple", "since", "size", "skip", "small", "some", "soon", "sort", "sound",
    "space", "split", "still", "stop", "store", "string", "sure", "switch", "take", "target",
    "than", "thanks", "that", "the", "their", "them", "then", "there", "these", "they",
    "thing", "think", "this", "those", "through", "time", "title", "today", "token", "top",
    "total", "track", "trigger", "true", "false", "try", "turn", "two", "under", "unit",
    "until", "use", "used", "using", "value", "very", "wait", "want", "warning", "was",
    "watch", "way", "week", "well", "were", "what", "when", "where", "which", "while",
    "who", "why", "will", "with", "without", "word", "words", "working", "would", "write",
    "wrong", "yes", "yet", "you", "your", "zero",
    # Days / months
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    "january", "february", "march", "april", "june", "july", "august", "september",
    "october", "november", "december",
    # Common Indonesian words
    "ada", "adalah", "agak", "agar", "aja", "akan", "aku", "ambil", "antara", "apa",
    "apakah", "atau", "awal", "bagian", "bagus", "bahwa", "baik", "bakal", "banyak",
    "baru", "bawah", "bebas", "beberapa", "begini", "begitu", "belum", "benar", "berarti",
    "berhasil", "berikut", "berisi", "besar", "biar", "biasa", "bikin", "bilang", "bisa",
    "boleh", "bro", "buat", "buka", "bukan", "butuh", "cara", "cari", "cek", "coba",
    "cocok", "cukup", "cuma", "dah", "dalam", "dan", "dapat", "dari", "daripada", "deh",
    "dekat", "dengan", "depan", "dia", "diatas", "dibawah", "dibuat", "dulu", "emang",
    "enak", "entah", "gak", "ganti", "gas", "gini", "gitu", "gua", "gue", "gw", "habis",
    "hanya", "hapus", "hari", "harian", "harus", "hasil", "ini", "ingin", "isi", "itu",
    "jadi", "jalan", "jangan", "jauh", "jelas", "juga", "kalau", "kali", "kalo", "kami",
    "kamu", "kan", "karena", "kata", "kayak", "keadaan", "kecil", "keluar", "kemarin",
    "kenapa", "kerja", "kerjaan", "keseluruhan", "ketika", "khusus", "kita", "kok",
    "komputer", "konteks", "kurang", "lagi", "lain", "langsung", "lanjut", "latar",
    "layar", "lebih", "lewat", "lihat", "lu", "lumayan", "macam", "maka", "makin",
    "malah", "mana", "mantap", "mari", "masalah", "masih", "masuk", "mau", "memang",
    "menjadi", "menurut", "mereka", "mesin", "misal", "misalnya", "mungkin", "nah",
    "nama", "nanti", "nggak", "nya", "oke", "oleh", "orang", "pada", "padahal", "pakai",
    "pake", "paket", "paling", "panjang", "pas", "pasang", "pasti", "pelajari", "penting",
    "perlu", "pertama", "punya", "ringan", "saat", "saja", "salah", "sama", "sampai",
    "sangat", "satu", "saya", "seakan", "sebab", "sebagai", "sebelum", "sebenarnya",
    "secara", "sedang", "sedikit", "sekarang", "sekali", "selain", "selalu", "selesai",
    "semalam", "semua", "sendiri", "seperti", "sering", "sesi", "sesuai", "setelah",
    "setiap", "siap", "sih", "simpan", "sini", "sisi", "soal", "suara", "suatu", "sudah",
    "supaya", "tadi", "tahu", "tambah", "tanpa", "tapi", "tau", "tekan", "tentang",
    "terakhir", "terbaik", "terbaru", "terjadi", "terlalu", "termasuk", "ternyata",
    "terus", "tetap", "tetapi", "tiap", "tidak", "tinggal", "tolong", "topik", "tulis",
    "ubah", "udah", "udh", "ulang", "untuk", "waktu", "yang",
    # Local machine username / hostname
    "marwhal", "e430", "ubuntu", "debian",
}

_SECRET_PREFIX_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{10,}|nvapi-[A-Za-z0-9_-]{10,}|AIza[A-Za-z0-9_-]{10,}|ghp_[A-Za-z0-9]{10,})\b"
)
_LONG_OPAQUE_RE = re.compile(r"\b[A-Za-z0-9_=-]{24,}\b")
_URL_QUERY_RE = re.compile(r"(https?://[^\s?#]+)\?[^\s]*")
_HEX_RE = re.compile(r"^[0-9a-fA-F]{6,}$")
_DATE_OR_NUM_RE = re.compile(r"^\d[\d._-]*$")


@dataclasses.dataclass
class DictationContext:
    """Compact, privacy-safe active context attached to a dictation request."""

    window_title: str = ""
    app_class: str = ""
    cwd_name: str = ""
    dynamic_terms: list[str] = dataclasses.field(default_factory=list)
    elapsed_ms: float = 0.0

    def prompt_hint(self) -> str:
        parts: list[str] = []
        if self.app_class:
            parts.append(f"App: {self.app_class}")
        if self.window_title:
            parts.append(f"Window: {self.window_title}")
        if self.cwd_name and self.cwd_name.lower() not in self.window_title.lower():
            parts.append(f"Workspace: {self.cwd_name}")
        return " | ".join(parts)


def sanitize_title(title: str, max_len: int = 120) -> str:
    """Remove potential secrets, query strings, and overly long tokens from a window title."""
    if not title:
        return ""
    cleaned = _URL_QUERY_RE.sub(r"\1", title)
    cleaned = _SECRET_PREFIX_RE.sub("[redacted]", cleaned)
    cleaned = _LONG_OPAQUE_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def _is_valid_term(token: str) -> bool:
    t = token.strip()
    if len(t) < 3 or len(t) > 36:
        return False
    low = t.lower()
    if low in _STOPWORDS:
        return False
    if _HEX_RE.match(t) or _DATE_OR_NUM_RE.match(t):
        return False
    if not any(ch.isalpha() for ch in t):
        return False
    if _SECRET_PREFIX_RE.search(t) or _LONG_OPAQUE_RE.match(t):
        return False
    return True


def extract_terms_from_identifier(name: str) -> list[str]:
    """Extract distinctive vocabulary terms from a folder, file, or project identifier.

    Example: 'katsyaa-desktop' -> ['Katsyaa'], 'neural-kats-pixel' -> ['Neural', 'Kats'].
    """
    if not name:
        return []
    stem = re.sub(r"\.(md|txt|py|ts|tsx|js|jsx|json|yaml|yml|toml|html|css|sh|png|jpg|webp|webm|wav|ogg)$", "", name, flags=re.I)
    if stem.startswith("."):
        return []
    raw_parts = re.split(r"[-_./\s:|()\[\]]+", stem)
    terms: list[str] = []
    seen: set[str] = set()
    for part in raw_parts:
        if not _is_valid_term(part):
            continue
        # Preserve mixed case (e.g. NeuralKats, HyperFrames, ThreeJS); title-case plain lowercase names.
        formatted = part.capitalize() if part.islower() else part
        key = formatted.lower()
        if key not in seen:
            seen.add(key)
            terms.append(formatted)
    return terms


def extract_proper_nouns_from_text(text: str, *, min_count: int = 1) -> list[str]:
    """Extract CamelCase, ALLCAPS acronyms, and distinctive TitleCase proper nouns from short text."""
    if not text:
        return []
    safe_text = _SECRET_PREFIX_RE.sub(" ", _URL_QUERY_RE.sub(" ", text))
    # Match CamelCase (e.g. NeuralKats, HyperFrames), TitleCase (Katsyaa), or acronyms (AGY, NIM, STT).
    candidates = re.findall(
        r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z]{2,24}|[A-Z]{2,6}\d?)\b",
        safe_text,
    )
    counts: collections.Counter[str] = collections.Counter()
    canonical: dict[str, str] = {}
    for cand in candidates:
        if not _is_valid_term(cand):
            continue
        key = cand.lower()
        counts[key] += 1
        # Prefer CamelCase or more-specific capitalization if seen multiple ways.
        if key not in canonical or (any(c.isupper() for c in cand[1:]) and not any(c.isupper() for c in canonical[key][1:])):
            canonical[key] = cand

    ranked = [
        canonical[k]
        for k, cnt in counts.most_common()
        if cnt >= min_count
    ]
    return ranked


def parse_xprop_window_info(xprop_output: str) -> tuple[list[str], str, int | None]:
    """Parse WM_CLASS, _NET_WM_NAME/WM_NAME, and _NET_WM_PID from combined xprop output."""
    classes: list[str] = []
    title = ""
    fallback_title = ""
    pid: int | None = None

    for line in xprop_output.splitlines():
        if line.startswith("WM_CLASS("):
            classes = parse_xprop_wm_class(line)
        elif line.startswith("_NET_WM_NAME(") and "=" in line:
            rhs = line.split("=", 1)[1].strip()
            m = re.match(r'^"(.*)"$', rhs)
            title = m.group(1) if m else rhs.strip('"')
        elif line.startswith("WM_NAME(") and "=" in line:
            rhs = line.split("=", 1)[1].strip()
            m = re.match(r'^"(.*)"$', rhs)
            fallback_title = m.group(1) if m else rhs.strip('"')
        elif line.startswith("_NET_WM_PID(") and "=" in line:
            rhs = line.split("=", 1)[1].strip()
            if rhs.isdigit():
                pid = int(rhs)

    return classes, title or fallback_title, pid


def _find_descendant_cwds(root_pid: int, *, max_depth: int = 3, max_pids: int = 24) -> list[Path]:
    """Inspect /proc descendant CWDs of a window PID (e.g. terminal shell working dir)."""
    cwds: list[Path] = []
    visited: set[int] = {root_pid}
    queue: list[tuple[int, int]] = [(root_pid, 0)]
    home = Path.home()

    while queue and len(visited) < max_pids:
        pid, depth = queue.pop(0)
        if depth > 0:
            try:
                cwd = Path(os.readlink(f"/proc/{pid}/cwd"))
                if cwd != home and cwd != Path("/") and cwd.is_dir():
                    cwds.append(cwd)
            except OSError:
                pass
        if depth >= max_depth:
            continue
        task_dir = Path(f"/proc/{pid}/task")
        try:
            for tid_entry in task_dir.iterdir():
                children_file = tid_entry / "children"
                if not children_file.is_file():
                    continue
                raw = children_file.read_text(encoding="utf-8", errors="ignore").strip()
                for tok in raw.split():
                    if tok.isdigit():
                        cpid = int(tok)
                        if cpid not in visited:
                            visited.add(cpid)
                            queue.append((cpid, depth + 1))
        except OSError:
            continue
    return cwds


def _pick_best_cwd(cwds: list[Path], window_title: str) -> Path | None:
    if not cwds:
        return None
    title_low = window_title.lower()
    # Prefer a CWD whose directory name appears in the active window title.
    for cwd in reversed(cwds):
        if cwd.name.lower() in title_low:
            return cwd
    # Otherwise prefer the deepest non-home path (most specific project directory).
    return max(cwds, key=lambda p: len(p.parts))


def extract_terms_from_window_title(title: str) -> list[str]:
    """Extract proper nouns, folder segments, and known symbol aliases (e.g. π -> Pi CLI) from window title."""
    if not title:
        return []
    terms: list[str] = []
    if "π" in title:
        terms.extend(["Pi", "Pi CLI"])
    terms.extend(extract_proper_nouns_from_text(title, min_count=1))
    # Also catch lowercase hyphenated folder names visible in terminal titles (e.g. ~/.../katsyaa-desktop).
    for path_seg in re.findall(r"[~/][A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", title):
        last_seg = path_seg.rstrip("/").rsplit("/", 1)[-1]
        terms.extend(extract_terms_from_identifier(last_seg))
    return _dedupe_terms(terms)


def capture_active_window_context() -> tuple[str, str, str, list[str]]:
    """Capture active X11 app class, sanitized title, workspace CWD name, and extracted terms."""
    if not os.environ.get("DISPLAY"):
        return "", "", "", []
    xdotool = shutil.which("xdotool")
    xprop = shutil.which("xprop")
    if not xdotool or not xprop:
        return "", "", "", []

    try:
        win_res = subprocess.run(
            [xdotool, "getactivewindow"],
            capture_output=True,
            text=True,
            timeout=0.6,
            check=False,
        )
        wid = win_res.stdout.strip()
        if win_res.returncode != 0 or not wid:
            return "", "", "", []

        prop_res = subprocess.run(
            [xprop, "-id", wid, "WM_CLASS", "_NET_WM_NAME", "WM_NAME", "_NET_WM_PID"],
            capture_output=True,
            text=True,
            timeout=0.8,
            check=False,
        )
        if prop_res.returncode != 0:
            return "", "", "", []
    except Exception:
        return "", "", "", []

    classes, raw_title, pid = parse_xprop_window_info(prop_res.stdout)
    app_class = classes[-1] if classes else ""
    title = sanitize_title(raw_title)

    cwd_path: Path | None = None
    if pid is not None:
        cwd_path = _pick_best_cwd(_find_descendant_cwds(pid), title)

    cwd_name = cwd_path.name if cwd_path else ""
    terms: list[str] = []
    if cwd_name:
        terms.extend(extract_terms_from_identifier(cwd_name))
        # Also skim non-hidden top-level entries inside the active project dir (fast, max 12 items).
        try:
            for idx, entry in enumerate(sorted(cwd_path.iterdir(), key=lambda p: p.name)):
                if idx >= 12:
                    break
                if entry.name.startswith(".") or any(s in entry.name.lower() for s in ("secret", "credential", "token", "key")):
                    continue
                terms.extend(extract_terms_from_identifier(entry.name))
        except OSError:
            pass

    if title:
        terms.extend(extract_terms_from_window_title(title))

    return app_class, title, cwd_name, _dedupe_terms(terms)


def harvest_workspace_terms(workspace_roots: Iterable[str | Path], *, max_entries_per_root: int = 20) -> list[str]:
    """Scan recent project folder/file names in workspace roots for distinctive vocabulary terms."""
    scored_entries: list[tuple[float, str]] = []
    for raw_root in workspace_roots:
        root = Path(raw_root).expanduser()
        if not root.is_dir():
            continue
        try:
            children = list(root.iterdir())
        except OSError:
            continue
        entries_with_mtime: list[tuple[float, Path]] = []
        for child in children:
            if child.name.startswith("."):
                continue
            try:
                mtime = child.stat().st_mtime
            except OSError:
                continue
            entries_with_mtime.append((mtime, child))
        entries_with_mtime.sort(key=lambda item: item[0], reverse=True)
        for mtime, child in entries_with_mtime[:max_entries_per_root]:
            scored_entries.append((mtime, child.name))

    scored_entries.sort(key=lambda item: item[0], reverse=True)
    terms: list[str] = []
    for _mtime, name in scored_entries:
        terms.extend(extract_terms_from_identifier(name))
    return _dedupe_terms(terms)


def harvest_session_terms(
    *,
    agy_brain_dir: Path = DEFAULT_AGY_BRAIN_DIR,
    hermes_db: Path = DEFAULT_HERMES_DB,
    max_age_hours: float = 72.0,
) -> list[str]:
    """Extract frequent proper nouns from recent AGY brain sessions and Hermes session titles."""
    terms: list[str] = []
    cutoff = time.time() - (max_age_hours * 3600.0)

    # 1. Recent AGY brain transcripts (read tail only, max 12 KB per recent session).
    if agy_brain_dir.is_dir():
        candidates: list[tuple[float, Path]] = []
        try:
            for conv_dir in agy_brain_dir.iterdir():
                if not conv_dir.is_dir():
                    continue
                for rel in (
                    Path(".system_generated/logs/transcript.jsonl"),
                    Path("task.md"),
                ):
                    p = conv_dir / rel
                    if p.is_file():
                        try:
                            mt = p.stat().st_mtime
                            if mt >= cutoff:
                                candidates.append((mt, p))
                        except OSError:
                            pass
        except OSError:
            pass

        candidates.sort(key=lambda item: item[0], reverse=True)
        for _mt, path in candidates[:3]:
            try:
                size = path.stat().st_size
                with open(path, "rb") as fh:
                    if size > 32768:
                        fh.seek(size - 32768)
                    tail_text = fh.read().decode("utf-8", errors="ignore")
                if path.suffix == ".jsonl":
                    user_texts: list[str] = []
                    for raw_line in tail_text.splitlines():
                        raw_line = raw_line.strip()
                        if not raw_line.startswith("{"):
                            continue
                        try:
                            obj = json.loads(raw_line)
                        except Exception:
                            continue
                        ev_type = obj.get("type")
                        if ev_type == "USER_INPUT" and isinstance(obj.get("content"), str):
                            user_texts.append(obj["content"])
                        elif ev_type == "PLANNER_RESPONSE" and isinstance(obj.get("response"), str):
                            user_texts.append(obj["response"])
                    if user_texts:
                        terms.extend(extract_proper_nouns_from_text("\n".join(user_texts[-12:]), min_count=1))
                else:
                    terms.extend(extract_proper_nouns_from_text(tail_text, min_count=2))
            except OSError:
                continue

    # 2. Recent Hermes session titles (read-only sqlite with tight timeout).
    if hermes_db.is_file():
        conn = None
        try:
            conn = sqlite3.connect(f"file:{hermes_db}?mode=ro", uri=True, timeout=0.3)
            rows = conn.execute(
                "SELECT title FROM sessions WHERE title IS NOT NULL ORDER BY started_at DESC LIMIT 12"
            ).fetchall()
            joined = "\n".join(str(r[0]) for r in rows if r and r[0])
            terms.extend(extract_proper_nouns_from_text(joined, min_count=1))
        except Exception:
            pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    return _dedupe_terms(terms)


def _dedupe_terms(terms: Iterable[str], *, exclude_lower: set[str] | None = None, limit: int | None = None) -> list[str]:
    seen: set[str] = set(exclude_lower or set())
    out: list[str] = []
    for raw in terms:
        t = raw.strip()
        if not t:
            continue
        key = t.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
        if limit is not None and len(out) >= limit:
            break
    return out


def _load_or_refresh_ambient_terms(
    cfg: dict[str, Any],
    *,
    state_dir: Path = DEFAULT_STATE_DIR,
    force_refresh: bool = False,
    agy_brain_dir: Path = DEFAULT_AGY_BRAIN_DIR,
    hermes_db: Path = DEFAULT_HERMES_DB,
) -> list[str]:
    ccfg = cfg.get("context", {})
    ttl = float(ccfg.get("cache_ttl_sec", 120))
    cache_path = state_dir / "context_cache.json"

    if not force_refresh and ttl > 0 and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and (time.time() - float(cached.get("ts", 0))) <= ttl:
                cached_terms = cached.get("terms", [])
                if isinstance(cached_terms, list):
                    return [str(t) for t in cached_terms if isinstance(t, str)]
        except Exception:
            pass

    ambient: list[str] = []
    if ccfg.get("harvest_workspaces", True):
        roots = ccfg.get("workspace_roots", [])
        ambient.extend(harvest_workspace_terms(roots))
    if ccfg.get("harvest_sessions", True):
        ambient.extend(harvest_session_terms(agy_brain_dir=agy_brain_dir, hermes_db=hermes_db))

    ambient = _dedupe_terms(ambient, limit=60)
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"ts": time.time(), "terms": ambient}, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError:
        pass
    return ambient


def gather_context(
    cfg: dict[str, Any],
    static_glossary: Iterable[str] = (),
    *,
    exclude_terms: Iterable[str] = (),
    include_window: bool = True,
    state_dir: Path = DEFAULT_STATE_DIR,
    force_refresh: bool = False,
    agy_brain_dir: Path = DEFAULT_AGY_BRAIN_DIR,
    hermes_db: Path = DEFAULT_HERMES_DB,
) -> DictationContext:
    """Gather active window context + cached ambient workspace/session terms quickly."""
    t0 = time.monotonic()
    ccfg = cfg.get("context", {})
    if not ccfg.get("enabled", True):
        return DictationContext(elapsed_ms=0.0)

    app_class = ""
    window_title = ""
    cwd_name = ""
    window_terms: list[str] = []
    if include_window and ccfg.get("use_active_window", True):
        app_class, window_title, cwd_name, window_terms = capture_active_window_context()

    ambient_terms = _load_or_refresh_ambient_terms(
        cfg,
        state_dir=state_dir,
        force_refresh=force_refresh,
        agy_brain_dir=agy_brain_dir,
        hermes_db=hermes_db,
    )

    static_lower = {
        t.strip().lower()
        for t in (*static_glossary, *exclude_terms)
        if t.strip()
    }
    max_terms = int(ccfg.get("max_dynamic_terms", 30))
    dynamic_terms = _dedupe_terms(
        [*window_terms, *ambient_terms],
        exclude_lower=static_lower,
        limit=max_terms,
    )
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
    return DictationContext(
        window_title=window_title,
        app_class=app_class,
        cwd_name=cwd_name,
        dynamic_terms=dynamic_terms,
        elapsed_ms=elapsed_ms,
    )
