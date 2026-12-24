"""X11 clipboard, active-window-aware auto-paste, desktop notifications, and sound cues."""

from __future__ import annotations

import contextlib
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Iterable

TERMINAL_CLASSES = frozenset({
    "gnome-terminal", "gnome-terminal-server", "kitty", "alacritty", "terminator",
    "xfce4-terminal", "tilix", "konsole", "wezterm", "wezterm-gui", "xterm",
    "uxterm", "urxvt", "st", "foot", "ghostty", "mate-terminal",
})

SOUND_FILES = {
    "start": ("/usr/share/sounds/freedesktop/stereo/message.oga", "/usr/share/sounds/freedesktop/stereo/audio-volume-change.oga"),
    "done": ("/usr/share/sounds/freedesktop/stereo/complete.oga", "/usr/share/sounds/freedesktop/stereo/message-new-instant.oga"),
    "error": ("/usr/share/sounds/freedesktop/stereo/dialog-warning.oga", "/usr/share/sounds/freedesktop/stereo/bell.oga"),
}

_QUOTED_RE = re.compile(r'"([^"]*)"')
_CLIP_TOOLS = (
    ("xclip", ["-selection", "clipboard", "-o"], ["-selection", "clipboard", "-in"]),
    ("xsel", ["--clipboard", "--output"], ["--clipboard", "--input"]),
)


def parse_xprop_wm_class(xprop_output: str) -> list[str]:
    if "=" not in xprop_output:
        return []
    return [s for m in _QUOTED_RE.findall(xprop_output.split("=", 1)[1]) if (s := m.strip())]


def is_terminal_window(window_class: str | Iterable[str]) -> bool:
    items = (window_class,) if isinstance(window_class, str) else window_class
    return any(c.strip().lower() in TERMINAL_CLASSES for c in items)


def paste_shortcut_for_class(window_class: str | Iterable[str]) -> str:
    return "ctrl+shift+v" if is_terminal_window(window_class) else "ctrl+v"


def read_clipboard() -> str | None:
    for tool, out_args, _ in _CLIP_TOOLS:
        if path := shutil.which(tool):
            res = subprocess.run([path, *out_args], capture_output=True, timeout=2, check=False)
            if res.returncode == 0:
                return res.stdout.decode("utf-8", errors="ignore")
    return None


def copy_to_clipboard(text: str) -> bool:
    payload = text.encode("utf-8")
    for tool, _, in_args in _CLIP_TOOLS:
        if path := shutil.which(tool):
            res = subprocess.run(
                [path, *in_args], input=payload, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3, check=False
            )
            return res.returncode == 0
    return False


def get_active_window_classes() -> list[str]:
    xdotool, xprop = shutil.which("xdotool"), shutil.which("xprop")
    if not xdotool or not xprop:
        return []
    win = subprocess.run([xdotool, "getactivewindow"], capture_output=True, text=True, timeout=2, check=False)
    wid = win.stdout.strip()
    if win.returncode != 0 or not wid:
        return []
    prop = subprocess.run([xprop, "-id", wid, "WM_CLASS"], capture_output=True, text=True, timeout=2, check=False)
    return parse_xprop_wm_class(prop.stdout) if prop.returncode == 0 else []


def inject_text(text: str, *, auto_paste: bool = True, restore_clipboard: bool = False, paste_delay_ms: int = 80) -> bool:
    previous = read_clipboard() if restore_clipboard else None
    if not copy_to_clipboard(text) or not auto_paste:
        return False
    xdotool = shutil.which("xdotool")
    if not xdotool:
        return False
    shortcut = paste_shortcut_for_class(get_active_window_classes())
    if paste_delay_ms > 0:
        time.sleep(paste_delay_ms / 1000.0)
    res = subprocess.run(
        [xdotool, "key", "--clearmodifiers", shortcut], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3, check=False
    )
    if restore_clipboard and previous is not None:
        time.sleep(0.15)
        copy_to_clipboard(previous)
    return res.returncode == 0


def _spawn_bg(cmd: list[str]) -> None:
    with contextlib.suppress(Exception):
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def notify(title: str, body: str = "", *, enabled: bool = True, timeout_ms: int = 2200) -> None:
    if enabled and (ns := shutil.which("notify-send")):
        _spawn_bg([ns, "-h", "string:x-canonical-private-synchronous:voice-dictate", "-t", str(timeout_ms), title, body])


def play_cue(kind: str, *, enabled: bool = True) -> None:
    if enabled and (paplay := shutil.which("paplay")):
        for path in SOUND_FILES.get(kind, ()):
            if Path(path).is_file():
                _spawn_bg([paplay, path])
                return
