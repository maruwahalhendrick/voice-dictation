"""Privacy-guarded active-window screenshot capture for opt-in Vision dictation mode."""

from __future__ import annotations

import dataclasses
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Iterable

DEFAULT_SENSITIVE_PATTERNS: tuple[str, ...] = (
    "keepass",
    "bitwarden",
    "1password",
    "lastpass",
    "enpass",
    "vaultwarden",
    "password",
    ".env",
    "secret",
    "credential",
    "private browsing",
    "incognito",
    "inprivate",
    "tor browser",
    "internet banking",
    "ibanking",
    "klikbca",
    "livin",
    "brimo",
    "bni mobile",
)


@dataclasses.dataclass
class VisionCaptureResult:
    """Result of an opt-in active-window capture (with guaranteed cleanup helper)."""

    image_path: Path | None
    size_bytes: int = 0
    elapsed_ms: float = 0.0
    skipped_reason: str = ""

    def cleanup(self) -> None:
        if self.image_path is not None:
            try:
                self.image_path.unlink(missing_ok=True)
            except OSError:
                pass


def is_sensitive_window(
    app_class: str,
    window_title: str,
    patterns: Iterable[str] | None = None,
) -> str | None:
    """Return the matched sensitive pattern if the active window should never be screenshotted."""
    haystack = f"{app_class} {window_title}".lower()
    if not haystack.strip():
        return None
    active_patterns = patterns if patterns is not None else DEFAULT_SENSITIVE_PATTERNS
    for pat in active_patterns:
        p = pat.strip().lower()
        if p and p in haystack:
            return p
    return None


def parse_window_geometry(shell_output: str) -> tuple[int, int, int, int] | None:
    """Parse X, Y, WIDTH, HEIGHT from `xdotool getactivewindow getwindowgeometry --shell`."""
    vals: dict[str, int] = {}
    for line in shell_output.splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().upper()
        v = v.strip()
        if k in ("X", "Y", "WIDTH", "HEIGHT"):
            try:
                vals[k] = int(v)
            except ValueError:
                return None
    if not all(k in vals for k in ("X", "Y", "WIDTH", "HEIGHT")):
        return None
    return vals["X"], vals["Y"], vals["WIDTH"], vals["HEIGHT"]


def clamp_geometry(
    x: int,
    y: int,
    width: int,
    height: int,
    screen_w: int,
    screen_h: int,
) -> tuple[int, int, int, int] | None:
    """Clamp window rectangle into screen bounds so ffmpeg x11grab never fails on offscreen edges."""
    if screen_w <= 0 or screen_h <= 0:
        return None
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(screen_w, x + width)
    y1 = min(screen_h, y + height)
    w = x1 - x0
    h = y1 - y0
    if w < 16 or h < 16:
        return None
    # Ensure even dimensions for clean ffmpeg scaling/JPEG encoding.
    w = w - (w % 2)
    h = h - (h % 2)
    if w < 16 or h < 16:
        return None
    return x0, y0, w, h


def _get_display_geometry(xdotool: str) -> tuple[int, int] | None:
    try:
        res = subprocess.run(
            [xdotool, "getdisplaygeometry"],
            capture_output=True,
            text=True,
            timeout=0.8,
            check=False,
        )
    except Exception:
        return None
    if res.returncode != 0:
        return None
    parts = res.stdout.strip().split()
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        return None
    return int(parts[0]), int(parts[1])


def _capture_via_ffmpeg_x11grab(
    out_jpg: Path,
    *,
    max_width: int,
    jpeg_quality: int,
) -> bool:
    display = os.environ.get("DISPLAY")
    xdotool = shutil.which("xdotool")
    ffmpeg = shutil.which("ffmpeg")
    if not display or not xdotool or not ffmpeg:
        return False

    try:
        geom_res = subprocess.run(
            [xdotool, "getactivewindow", "getwindowgeometry", "--shell"],
            capture_output=True,
            text=True,
            timeout=0.8,
            check=False,
        )
    except Exception:
        return False
    if geom_res.returncode != 0:
        return False

    raw_geom = parse_window_geometry(geom_res.stdout)
    if raw_geom is None:
        return False

    screen = _get_display_geometry(xdotool)
    if screen is not None:
        clamped = clamp_geometry(*raw_geom, screen[0], screen[1])
    else:
        clamped = clamp_geometry(*raw_geom, 10000, 10000)
    if clamped is None:
        return False
    x, y, w, h = clamped

    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "x11grab",
        "-video_size",
        f"{w}x{h}",
        "-i",
        f"{display}+{x},{y}",
        "-frames:v",
        "1",
        "-vf",
        f"scale='min({max_width},iw)':-2",
        "-q:v",
        str(jpeg_quality),
        str(out_jpg),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=3.0, check=False)
    except Exception:
        return False
    return res.returncode == 0 and out_jpg.is_file() and out_jpg.stat().st_size > 0


def _capture_via_gnome_screenshot(
    out_jpg: Path,
    *,
    max_width: int,
    jpeg_quality: int,
) -> bool:
    gs = shutil.which("gnome-screenshot")
    ffmpeg = shutil.which("ffmpeg")
    if not gs or not ffmpeg:
        return False
    with tempfile.TemporaryDirectory(prefix="vd-gs-") as tmpdir:
        raw_png = Path(tmpdir) / "win.png"
        try:
            r1 = subprocess.run([gs, "-w", "-f", str(raw_png)], capture_output=True, timeout=3.0, check=False)
            if r1.returncode != 0 or not raw_png.is_file():
                return False
            r2 = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(raw_png),
                    "-vf",
                    f"scale='min({max_width},iw)':-2",
                    "-q:v",
                    str(jpeg_quality),
                    str(out_jpg),
                ],
                capture_output=True,
                timeout=3.0,
                check=False,
            )
        except Exception:
            return False
    return r2.returncode == 0 and out_jpg.is_file() and out_jpg.stat().st_size > 0


def capture_active_window_jpeg(
    *,
    app_class: str = "",
    window_title: str = "",
    max_width: int = 1024,
    jpeg_quality: int = 6,
    sensitive_patterns: Iterable[str] | None = None,
    out_dir: Path = Path("/tmp"),
) -> VisionCaptureResult:
    """Capture a compact JPEG of the active X11 window unless blocked by the privacy guard."""
    t0 = time.monotonic()
    matched = is_sensitive_window(app_class, window_title, patterns=sensitive_patterns)
    if matched is not None:
        return VisionCaptureResult(
            image_path=None,
            elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
            skipped_reason=f"sensitive:{matched}",
        )

    if not os.environ.get("DISPLAY"):
        return VisionCaptureResult(
            image_path=None,
            elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
            skipped_reason="no_display",
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    fd, raw_path = tempfile.mkstemp(prefix="vd-vision-", suffix=".jpg", dir=str(out_dir))
    os.close(fd)
    out_jpg = Path(raw_path)

    ok = _capture_via_ffmpeg_x11grab(out_jpg, max_width=max_width, jpeg_quality=jpeg_quality)
    if not ok:
        ok = _capture_via_gnome_screenshot(out_jpg, max_width=max_width, jpeg_quality=jpeg_quality)

    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
    if not ok:
        out_jpg.unlink(missing_ok=True)
        return VisionCaptureResult(
            image_path=None,
            elapsed_ms=elapsed_ms,
            skipped_reason="capture_failed",
        )

    return VisionCaptureResult(
        image_path=out_jpg,
        size_bytes=out_jpg.stat().st_size,
        elapsed_ms=elapsed_ms,
    )
