"""Fast, privacy-safe dynamic context grabber for active window, workspace, and recent AI sessions."""

from __future__ import annotations

import collections, contextlib, dataclasses, heapq, json, os, re, shutil, subprocess, time
from pathlib import Path
from typing import Any, Iterable

from voice_dictation.config import DEFAULT_STATE_DIR
from voice_dictation.injector import parse_xprop_wm_class

DEFAULT_AGY_BRAIN_DIR = Path.home() / ".gemini/antigravity-cli/brain"
DEFAULT_HERMES_DB = Path.home() / ".hermes/state.db"

_STOPWORDS: frozenset[str] = frozenset((
    "app apps archive assets audit audits avatar backup base benchmark bin build cache check clean cleanup cli client code config core cron data debug default demo deploy desktop dev dictation dir doc docs document download downloads draft driven edge edit editor engine env error etc example experiment experiments export exports file files final fix folder frame frontend backend full general gif git google chrome brave firefox gnome terminal server bash zsh home html http https image images index info init input install inventory journal json key keys last legacy lib linux list live local log logs main master media meme mint misc mode model models module mozilla name new next node note notes old open opt osint out output outputs overlay package page part path pdf pixel plan plans plugin private prod profile project projects prompt prompts public puppet python readme release repair repo report reports research result results review root run runtime sample scam scene script scripts search secret secrets service session sessions setting settings setup share shell short shorts site skill skills source sources spec specs src start state status step steps storage studio style summary sync system tab task tasks temp template test tests text theme tmp todo tool tools tracer transcript trial type types untitled update user users usr util utils var version video view visual voice vscode web wiki window work workflow workspace yaml yml "
    "about after all also and any are ask assistant back been before being best both but can change changes chat close come command complete context continue copy could create current date day days delete detail details diff does done down each else end even every find first for from get give good great group guide had has have help here high how into issue issues item items just keep know large later less let like line lines load long look made make many may message messages might more most move much must need needs never nice none not now number off once one only option order other our over own pass paste please point post print problem process push put query quick read ready real recent record remove reply request reset response retry return right rule rules safe same save screen see select send set should show side simple since size skip small some soon sort sound space split still stop store string sure switch take target than thanks that the their them then there these they thing think this those through time title today token top total track trigger true false try turn two under unit until use used using value very wait want warning was watch way week well were what when where which while who why will with without word words working would write wrong yes yet you your zero "
    "monday tuesday wednesday thursday friday saturday sunday jan feb mar apr may jun jul aug sep oct nov dec january february march april june july august september october november december "
    "senin selasa rabu kamis jumat sabtu minggu januari februari maret april mei juni juli agustus september oktober november desember "
    "animation bot compare forensic generate gratitude hero injection pengujian recap scoring weekly cuman lalu seingat entar sisanya intinya makanya soalnya pokoknya jalankan selection "
    "opsi evaluasi bahas fase ukuran berat disk stack tier dense rate history multi optional binary cloud entity glossary finetune fokus sobat "
    "ada adalah agak agar aja akan aku ambil antara apa apakah atau awal bagian bagus bahwa baik bakal banyak baru bawah bebas beberapa begini begitu belum benar berarti berhasil berikut berisi besar biar biasa bikin bilang bisa boleh bro buat buka bukan butuh cara cari cek coba cocok cukup cuma dah dalam dan dapat dari daripada deh dekat dengan depan dia diatas dibawah dibuat dulu emang enak entah gak ganti gas gini gitu gua gue gw habis hanya hapus hari harian harus hasil ini ingin isi itu jadi jalan jangan jauh jelas juga kalau kali kalo kami kamu kan karena kata kayak keadaan kecil keluar kemarin kenapa kerja kerjaan keseluruhan ketika khusus kita kok komputer konteks kurang lagi lain langsung lanjut latar layar lebih lewat lihat lu lumayan macam maka makin malah mana mantap mari masalah masih masuk mau memang menjadi menurut mereka mesin misal misalnya mungkin nah nama nanti nggak nya oke oleh orang pada padahal pakai pake paket paling panjang pas pasang pasti pelajari penting perlu pertama punya ringan saat saja salah sama sampai sangat satu saya seakan sebab sebagai sebelum sebenarnya secara sedang sedikit sekarang sekali selain selalu selesai semalam semua sendiri seperti sering sesi sesuai setelah setiap siap sih simpan sini sisi soal suara suatu sudah supaya tadi tahu tambah tanpa tapi tau tekan tentang terakhir terbaik terbaru terjadi terlalu termasuk ternyata terus tetap tetapi tiap tidak tinggal tolong topik tulis ubah udah udh ulang untuk waktu yang marwhal e430 ubuntu debian"
).split())

_SECRET_PREFIX_RE = re.compile(r"(?<![A-Za-z0-9-])(?:sk-[A-Za-z0-9_-]{10,}|nvapi-[A-Za-z0-9_-]{10,}|AIza[A-Za-z0-9_-]{10,}|ghp_[A-Za-z0-9]{10,})(?![A-Za-z0-9-])")
_LONG_OPAQUE_RE = re.compile(r"\b[A-Za-z0-9_=-]{24,}\b")
_URL_USERINFO_RE = re.compile(r"(https?://)[^\s/@]+@", flags=re.I)
_URL_QUERY_RE = re.compile(r"(https?://[^\s?#]+)\?[^\s]*", flags=re.I)
_HEX_RE = re.compile(r"^[0-9a-fA-F]{6,}$")
_DATE_OR_NUM_RE = re.compile(r"^\d[\d._-]*$")
_WS_RE = re.compile(r"\s+")
_EXT_RE = re.compile(r"\.(?:md|txt|py|ts|tsx|js|jsx|json|yaml|yml|toml|html|css|sh|png|jpg|webp|webm|wav|ogg)$", flags=re.I)
_SPLIT_RE = re.compile(r"[-_./\s:|()\[\]]+")
_NOUN_RE = re.compile(r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z]{2,24}|[A-Z]{2,6}\d?)\b")
_PATH_SEG_RE = re.compile(r"[~/][A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*")
_QUOTED_LINE_RE = re.compile(r'^"(.*)"$')


@dataclasses.dataclass
class DictationContext:
    window_title: str = ""
    app_class: str = ""
    cwd_name: str = ""
    dynamic_terms: list[str] = dataclasses.field(default_factory=list)
    elapsed_ms: float = 0.0
    window_terms: list[str] = dataclasses.field(default_factory=list)

    def prompt_hint(self) -> str:
        return " | ".join(p for p in (
            f"App: {self.app_class}" if self.app_class else "",
            f"Window: {self.window_title}" if self.window_title else "",
            f"Workspace: {self.cwd_name}" if self.cwd_name and self.cwd_name.lower() not in self.window_title.lower() else "",
        ) if p)


def sanitize_title(title: str, max_len: int = 120) -> str:
    if not title or max_len <= 0:
        return ""
    cleaned = _WS_RE.sub(" ", _LONG_OPAQUE_RE.sub("", _SECRET_PREFIX_RE.sub("[redacted]", _URL_QUERY_RE.sub(r"\1", _URL_USERINFO_RE.sub(r"\1", title))))).strip()
    if len(cleaned) > max_len:
        return "…" if max_len == 1 else cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def _is_valid_term(token: str) -> bool:
    t = token.strip()
    return 3 <= len(t) <= 36 and t.lower() not in _STOPWORDS and not _HEX_RE.match(t) and not _DATE_OR_NUM_RE.match(t) and any(c.isalpha() for c in t) and not _SECRET_PREFIX_RE.search(t) and not _LONG_OPAQUE_RE.match(t)


def extract_terms_from_identifier(name: str) -> list[str]:
    if not name or (stem := _EXT_RE.sub("", name)).startswith("."):
        return []
    return _dedupe_terms(p.capitalize() if p.islower() else p for p in _SPLIT_RE.split(stem) if _is_valid_term(p))


def extract_proper_nouns_from_text(text: str, *, min_count: int = 1) -> list[str]:
    if not text:
        return []
    safe = _SECRET_PREFIX_RE.sub(" ", _URL_QUERY_RE.sub(" ", _URL_USERINFO_RE.sub(r"\1", text)))
    counts: collections.Counter[str] = collections.Counter()
    canonical: dict[str, str] = {}
    non_start_or_special: set[str] = set()
    for m in _NOUN_RE.finditer(safe):
        cand = m.group(0)
        if not _is_valid_term(cand):
            continue
        key = cand.lower()
        counts[key] += 1
        if key not in canonical or (any(c.isupper() for c in cand[1:]) and not any(c.isupper() for c in canonical[key][1:])):
            canonical[key] = cand
        prefix = safe[: m.start()].rstrip()
        is_sent_start = not prefix or prefix[-1] in ".!?\n\"'"
        is_title_only = cand[0].isupper() and cand[1:].islower()
        if not is_sent_start or not is_title_only:
            non_start_or_special.add(key)
    return [
        canonical[k]
        for k, cnt in counts.most_common()
        if cnt >= min_count and (cnt >= 2 or k in non_start_or_special)
    ]


def parse_xprop_window_info(xprop_output: str) -> tuple[list[str], str, int | None]:
    classes, title, fallback, pid = [], "", "", None
    for line in xprop_output.splitlines():
        if line.startswith("WM_CLASS("):
            classes = parse_xprop_wm_class(line)
        elif "=" in line:
            rhs = line.split("=", 1)[1].strip()
            if line.startswith("_NET_WM_NAME("):
                title = m.group(1) if (m := _QUOTED_LINE_RE.match(rhs)) else rhs.strip('"')
            elif line.startswith("WM_NAME("):
                fallback = m.group(1) if (m := _QUOTED_LINE_RE.match(rhs)) else rhs.strip('"')
            elif line.startswith("_NET_WM_PID(") and rhs.isdigit():
                pid = int(rhs)
    return classes, title or fallback, pid


def _find_descendant_cwds(root_pid: int, *, max_depth: int = 3, max_pids: int = 24) -> list[Path]:
    cwds, visited, queue, home = [], {root_pid}, collections.deque([(root_pid, 0)]), Path.home()
    while queue and len(visited) < max_pids:
        pid, depth = queue.popleft()
        if depth > 0:
            with contextlib.suppress(OSError):
                cwd = Path(os.readlink(f"/proc/{pid}/cwd"))
                if cwd != home and cwd != Path("/") and cwd.is_dir():
                    cwds.append(cwd)
        if depth >= max_depth:
            continue
        with contextlib.suppress(OSError):
            for entry in os.scandir(f"/proc/{pid}/task"):
                with contextlib.suppress(OSError):
                    for tok in Path(entry.path, "children").read_text(encoding="ascii", errors="ignore").split():
                        if tok.isdigit() and (cpid := int(tok)) not in visited:
                            visited.add(cpid)
                            queue.append((cpid, depth + 1))
    return cwds


def _pick_best_cwd(cwds: list[Path], window_title: str) -> Path | None:
    if not cwds:
        return None
    low = window_title.lower()
    return next((c for c in reversed(cwds) if c.name.lower() in low), max(cwds, key=lambda p: len(p.parts)))


def extract_terms_from_window_title(title: str) -> list[str]:
    if not title:
        return []
    terms = (["Pi", "Pi CLI"] if "π" in title else []) + extract_proper_nouns_from_text(title, min_count=1)
    for seg in _PATH_SEG_RE.findall(title):
        terms.extend(extract_terms_from_identifier(seg.rstrip("/").rsplit("/", 1)[-1]))
    return _dedupe_terms(terms)


def capture_active_window_context() -> tuple[str, str, str, list[str]]:
    if not os.environ.get("DISPLAY") or not (xdotool := shutil.which("xdotool")) or not (xprop := shutil.which("xprop")):
        return "", "", "", []
    try:
        win = subprocess.run([xdotool, "getactivewindow"], capture_output=True, text=True, timeout=0.6, check=False)
        if win.returncode != 0 or not (wid := win.stdout.strip()):
            return "", "", "", []
        prop = subprocess.run([xprop, "-id", wid, "WM_CLASS", "_NET_WM_NAME", "WM_NAME", "_NET_WM_PID"], capture_output=True, text=True, timeout=0.8, check=False)
        if prop.returncode != 0:
            return "", "", "", []
    except Exception:
        return "", "", "", []

    classes, raw_title, pid = parse_xprop_window_info(prop.stdout)
    app_class, title = (classes[-1] if classes else ""), sanitize_title(raw_title)
    cwd_path = _pick_best_cwd(_find_descendant_cwds(pid), title) if pid is not None else None
    cwd_name = cwd_path.name if cwd_path else ""
    terms = extract_terms_from_identifier(cwd_name) if cwd_name else []
    if cwd_path is not None:
        with contextlib.suppress(OSError):
            for nm in sorted(e.name for e in os.scandir(cwd_path))[:12]:
                if not nm.startswith(".") and not any(s in nm.lower() for s in ("secret", "credential", "token", "key")):
                    terms.extend(extract_terms_from_identifier(nm))
    if title:
        terms.extend(extract_terms_from_window_title(title))
    return app_class, title, cwd_name, _dedupe_terms(terms)


def harvest_workspace_terms(workspace_roots: Iterable[str | Path], *, max_entries_per_root: int = 20) -> list[str]:
    scored: list[tuple[float, str]] = []
    for raw_root in workspace_roots:
        root = Path(raw_root).expanduser()
        if not root.is_dir():
            continue
        entries: list[tuple[float, str]] = []
        with contextlib.suppress(OSError):
            with os.scandir(root) as it:
                for e in it:
                    if not e.name.startswith("."):
                        with contextlib.suppress(OSError):
                            entries.append((e.stat(follow_symlinks=False).st_mtime, e.name))
        scored.extend(heapq.nlargest(max_entries_per_root, entries, key=lambda x: x[0]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return _dedupe_terms(t for _, nm in scored for t in extract_terms_from_identifier(nm))


def harvest_session_terms(*, agy_brain_dir: Path = DEFAULT_AGY_BRAIN_DIR, hermes_db: Path = DEFAULT_HERMES_DB, max_age_hours: float = 72.0) -> list[str]:
    terms, cutoff = [], time.time() - max_age_hours * 3600.0
    if agy_brain_dir.is_dir():
        cands: list[tuple[float, Path]] = []
        with contextlib.suppress(OSError):
            for entry in os.scandir(agy_brain_dir):
                if entry.is_dir():
                    for rel in (".system_generated/logs/transcript.jsonl", "task.md"):
                        p = Path(entry.path, rel)
                        with contextlib.suppress(OSError):
                            if (mt := p.stat().st_mtime) >= cutoff:
                                cands.append((mt, p))
        for _, path in heapq.nlargest(3, cands, key=lambda x: x[0]):
            with contextlib.suppress(OSError):
                with open(path, "rb") as fh:
                    fh.seek(max(0, path.stat().st_size - 65536))
                    tail = fh.read().decode("utf-8", errors="ignore")
                if path.suffix == ".jsonl":
                    texts = []
                    for ln in tail.splitlines():
                        if (s := ln.strip()).startswith("{"):
                            with contextlib.suppress(Exception):
                                obj = json.loads(s)
                                if obj.get("type") == "PLANNER_RESPONSE":
                                    val = obj.get("content") or obj.get("response")
                                    if isinstance(val, str) and val.strip():
                                        texts.append(val)
                    if texts:
                        terms.extend(extract_proper_nouns_from_text("\n".join(texts[-8:]), min_count=2))
                else:
                    terms.extend(extract_proper_nouns_from_text(tail, min_count=2))

    if hermes_db.is_file():
        import sqlite3
        with contextlib.suppress(Exception):
            with contextlib.closing(sqlite3.connect(f"file:{hermes_db}?mode=ro", uri=True, timeout=0.3)) as conn:
                rows = conn.execute("SELECT title FROM sessions WHERE title IS NOT NULL ORDER BY started_at DESC LIMIT 12").fetchall()
                terms.extend(extract_proper_nouns_from_text("\n".join(str(r[0]) for r in rows if r and r[0]), min_count=1))
    return _dedupe_terms(terms)


def _dedupe_terms(terms: Iterable[str], *, exclude_lower: set[str] | None = None, limit: int | None = None) -> list[str]:
    if limit is not None and limit <= 0:
        return []
    seen, out = set(exclude_lower or ()), []
    for raw in terms:
        if (t := raw.strip()) and (key := t.lower()) not in seen:
            seen.add(key)
            out.append(t)
            if limit is not None and len(out) >= limit:
                break
    return out


def _load_or_refresh_ambient_terms(
    cfg: dict[str, Any], *, state_dir: Path = DEFAULT_STATE_DIR, force_refresh: bool = False,
    agy_brain_dir: Path = DEFAULT_AGY_BRAIN_DIR, hermes_db: Path = DEFAULT_HERMES_DB,
) -> list[str]:
    ccfg = cfg.get("context", {})
    ttl, cache_path = float(ccfg.get("cache_ttl_sec", 120)), state_dir / "context_cache.json"
    if not force_refresh and ttl > 0 and cache_path.is_file():
        with contextlib.suppress(Exception):
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and 0.0 <= (time.time() - float(cached.get("ts", 0))) <= ttl and isinstance(cached.get("terms"), list):
                return [t for t in cached["terms"] if isinstance(t, str)]
    ambient: list[str] = []
    if ccfg.get("harvest_sessions", True):
        ambient.extend(harvest_session_terms(agy_brain_dir=agy_brain_dir, hermes_db=hermes_db))
    if ccfg.get("harvest_workspaces", True):
        ambient.extend(harvest_workspace_terms(ccfg.get("workspace_roots", [])))
    ambient = _dedupe_terms(ambient, limit=60)
    with contextlib.suppress(OSError):
        state_dir.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"ts": time.time(), "terms": ambient}, ensure_ascii=False), encoding="utf-8")
    return ambient


def gather_context(
    cfg: dict[str, Any], static_glossary: Iterable[str] = (), *, exclude_terms: Iterable[str] = (),
    include_window: bool = True, state_dir: Path = DEFAULT_STATE_DIR, force_refresh: bool = False,
    agy_brain_dir: Path = DEFAULT_AGY_BRAIN_DIR, hermes_db: Path = DEFAULT_HERMES_DB,
) -> DictationContext:
    t0 = time.monotonic()
    ccfg = cfg.get("context", {})
    if not ccfg.get("enabled", True):
        return DictationContext(elapsed_ms=0.0)
    app_class, title, cwd_name, win_terms = capture_active_window_context() if include_window and ccfg.get("use_active_window", True) else ("", "", "", [])
    ambient = _load_or_refresh_ambient_terms(cfg, state_dir=state_dir, force_refresh=force_refresh, agy_brain_dir=agy_brain_dir, hermes_db=hermes_db)
    static_low = {s.lower() for t in (*static_glossary, *exclude_terms) if (s := t.strip())}
    for t in static_glossary:
        if " " in t.strip():
            parts = [p for p in t.split() if len(p) >= 3]
            if len(parts) >= 2:
                static_low.update(p.lower() for p in parts)
        elif any(c.isupper() for c in t[1:]) and any(c.islower() for c in t):
            parts = [p for p in re.findall(r"[A-Z][a-z]+", t) if len(p) >= 4]
            if len(parts) >= 2:
                static_low.update(p.lower() for p in parts)
    dynamic = _dedupe_terms([*win_terms, *ambient], exclude_lower=static_low, limit=int(ccfg.get("max_dynamic_terms", 12)))
    clean_win = _dedupe_terms(win_terms, exclude_lower={t.strip().lower() for t in exclude_terms if t.strip()})
    return DictationContext(title, app_class, cwd_name, dynamic, round((time.monotonic() - t0) * 1000.0, 2), window_terms=clean_win)
