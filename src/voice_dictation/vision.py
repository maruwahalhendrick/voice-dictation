"""Privacy-guarded active-window screenshot capture for opt-in Vision dictation mode."""

from __future__ import annotations

import contextlib, dataclasses, os, shutil, subprocess, tempfile, time, unicodedata
from pathlib import Path
from typing import Iterable

DEFAULT_SENSITIVE_PATTERNS: tuple[str, ...] = (
    "keepass", "bitwarden", "1password", "lastpass", "enpass", "vaultwarden", "password",
    ".env", "secret", "credential", "private browsing", "incognito", "inprivate",
    "tor browser", "internet banking", "ibanking", "klikbca", "livin", "brimo", "bni mobile",
)


@dataclasses.dataclass
class VisionCaptureResult:
    image_path: Path | None
    size_bytes: int = 0
    elapsed_ms: float = 0.0
    skipped_reason: str = ""

    def cleanup(self) -> None:
        if self.image_path is not None:
            with contextlib.suppress(OSError):
                self.image_path.unlink(missing_ok=True)


def _norm_privacy(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", text) if unicodedata.category(ch) != "Cf").casefold()


def is_sensitive_window(app_class: str, window_title: str, patterns: Iterable[str] | None = None) -> str | None:
    fields = tuple(f for f in (_norm_privacy(app_class), _norm_privacy(window_title)) if f.strip())
    if not fields:
        return None
    for pat in (*DEFAULT_SENSITIVE_PATTERNS, *(tuple(patterns) if patterns is not None else ())):
        if (p := _norm_privacy(pat).strip()) and any(p in f for f in fields):
            return p
    return None


def parse_window_geometry(shell_output: str) -> tuple[int, int, int, int] | None:
    vals: dict[str, int] = {}
    for line in shell_output.splitlines():
        if "=" in line:
            k, v = (s.strip() for s in line.split("=", 1))
            if (ku := k.upper()) in ("X", "Y", "WIDTH", "HEIGHT"):
                try:
                    vals[ku] = int(v)
                except ValueError:
                    return None
    return (vals["X"], vals["Y"], vals["WIDTH"], vals["HEIGHT"]) if len(vals) == 4 else None


def clamp_geometry(x: int, y: int, width: int, height: int, screen_w: int, screen_h: int) -> tuple[int, int, int, int] | None:
    if screen_w <= 0 or screen_h <= 0:
        return None
    x0, y0 = max(0, x), max(0, y)
    w, h = min(screen_w, x + width) - x0, min(screen_h, y + height) - y0
    w -= w % 2
    h -= h % 2
    return (x0, y0, w, h) if (w >= 16 and h >= 16) else None


def _run_ffmpeg_scale(ffmpeg: str, in_args: list[str], out_jpg: Path, max_width: int, jpeg_quality: int) -> bool:
    cmd = [ffmpeg, "-y", "-loglevel", "error", *in_args, "-vf", f"scale='min({max_width},iw)':-2", "-q:v", str(jpeg_quality), str(out_jpg)]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=3.0, check=False)
    except Exception:
        return False
    return res.returncode == 0 and out_jpg.is_file() and out_jpg.stat().st_size > 0


def _capture_via_ffmpeg_x11grab(out_jpg: Path, *, max_width: int, jpeg_quality: int) -> bool:
    display, xdotool, ffmpeg = os.environ.get("DISPLAY"), shutil.which("xdotool"), shutil.which("ffmpeg")
    if not display or not xdotool or not ffmpeg:
        return False
    try:
        g_res = subprocess.run([xdotool, "getactivewindow", "getwindowgeometry", "--shell"], capture_output=True, text=True, timeout=0.8, check=False)
        d_res = subprocess.run([xdotool, "getdisplaygeometry"], capture_output=True, text=True, timeout=0.8, check=False)
    except Exception:
        return False
    if (raw := parse_window_geometry(g_res.stdout) if g_res.returncode == 0 else None) is None:
        return False
    parts = d_res.stdout.strip().split() if d_res.returncode == 0 else []
    sw, sh = (int(parts[0]), int(parts[1])) if len(parts) == 2 and all(p.isdigit() for p in parts) else (10000, 10000)
    if (clamped := clamp_geometry(*raw, sw, sh)) is None:
        return False
    x, y, w, h = clamped
    return _run_ffmpeg_scale(ffmpeg, ["-f", "x11grab", "-video_size", f"{w}x{h}", "-i", f"{display}+{x},{y}", "-frames:v", "1"], out_jpg, max_width, jpeg_quality)


def _capture_via_gnome_screenshot(out_jpg: Path, *, max_width: int, jpeg_quality: int) -> bool:
    if not (gs := shutil.which("gnome-screenshot")) or not (ffmpeg := shutil.which("ffmpeg")):
        return False
    with tempfile.TemporaryDirectory(prefix="vd-gs-") as tmpdir:
        raw_png = Path(tmpdir) / "win.png"
        try:
            r1 = subprocess.run([gs, "-w", "-f", str(raw_png)], capture_output=True, timeout=3.0, check=False)
        except Exception:
            return False
        return r1.returncode == 0 and raw_png.is_file() and _run_ffmpeg_scale(ffmpeg, ["-i", str(raw_png)], out_jpg, max_width, jpeg_quality)


def capture_active_window_jpeg(*, app_class: str = "", window_title: str = "", max_width: int = 1024, jpeg_quality: int = 6, sensitive_patterns: Iterable[str] | None = None, out_dir: Path = Path("/tmp")) -> VisionCaptureResult:
    t0 = time.monotonic()
    ms = lambda: round((time.monotonic() - t0) * 1000.0, 2)
    if matched := is_sensitive_window(app_class, window_title, patterns=sensitive_patterns):
        return VisionCaptureResult(None, elapsed_ms=ms(), skipped_reason=f"sensitive:{matched}")
    if not os.environ.get("DISPLAY"):
        return VisionCaptureResult(None, elapsed_ms=ms(), skipped_reason="no_display")
    out_dir.mkdir(parents=True, exist_ok=True)
    fd, raw_path = tempfile.mkstemp(prefix="vd-vision-", suffix=".jpg", dir=str(out_dir))
    os.close(fd)
    out_jpg = Path(raw_path)
    ok = _capture_via_ffmpeg_x11grab(out_jpg, max_width=max_width, jpeg_quality=jpeg_quality) or _capture_via_gnome_screenshot(out_jpg, max_width=max_width, jpeg_quality=jpeg_quality)
    if not ok:
        out_jpg.unlink(missing_ok=True)
        return VisionCaptureResult(None, elapsed_ms=ms(), skipped_reason="capture_failed")
    return VisionCaptureResult(out_jpg, size_bytes=out_jpg.stat().st_size, elapsed_ms=ms())
