"""X11 clipboard, active-window-aware auto-paste, desktop notifications, and sound cues."""

from __future__ import annotations

import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Iterable

TERMINAL_CLASSES = {
    "gnome-terminal",
    "gnome-terminal-server",
    "kitty",
    "alacritty",
    "terminator",
    "xfce4-terminal",
    "tilix",
    "konsole",
    "wezterm",
    "wezterm-gui",
    "xterm",
    "uxterm",
    "urxvt",
    "st",
    "foot",
    "ghostty",
    "mate-terminal",
}

SOUND_FILES = {
    "start": [
        "/usr/share/sounds/freedesktop/stereo/message.oga",
        "/usr/share/sounds/freedesktop/stereo/audio-volume-change.oga",
    ],
    "done": [
        "/usr/share/sounds/freedesktop/stereo/complete.oga",
        "/usr/share/sounds/freedesktop/stereo/message-new-instant.oga",
    ],
    "error": [
        "/usr/share/sounds/freedesktop/stereo/dialog-warning.oga",
        "/usr/share/sounds/freedesktop/stereo/bell.oga",
    ],
}


def parse_xprop_wm_class(xprop_output: str) -> list[str]:
    """Extract quoted class names from `xprop -id <wid> WM_CLASS` output."""
    if "=" not in xprop_output:
        return []
    rhs = xprop_output.split("=", 1)[1]
    return [m.strip() for m in re.findall(r'"([^"]*)"', rhs) if m.strip()]


def is_terminal_window(window_class: str | Iterable[str]) -> bool:
    """Return True if any active X11 WM_CLASS entry belongs to a terminal emulator."""
    if isinstance(window_class, str):
        return window_class.strip().lower() in TERMINAL_CLASSES
    return any(c.strip().lower() in TERMINAL_CLASSES for c in window_class)


def paste_shortcut_for_class(window_class: str | Iterable[str]) -> str:
    """Choose Ctrl+Shift+V for terminals and Ctrl+V for standard GUI apps."""
    return "ctrl+shift+v" if is_terminal_window(window_class) else "ctrl+v"


def read_clipboard() -> str | None:
    """Best-effort read of current X11 clipboard text."""
    xclip = shutil.which("xclip")
    if xclip:
        res = subprocess.run(
            [xclip, "-selection", "clipboard", "-o"],
            capture_output=True,
            timeout=2,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.decode("utf-8", errors="ignore")
    xsel = shutil.which("xsel")
    if xsel:
        res = subprocess.run(
            [xsel, "--clipboard", "--output"],
            capture_output=True,
            timeout=2,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.decode("utf-8", errors="ignore")
    return None


def copy_to_clipboard(text: str) -> bool:
    """Write UTF-8 text to the X11 clipboard via xclip or xsel."""
    payload = text.encode("utf-8")
    xclip = shutil.which("xclip")
    if xclip:
        res = subprocess.run(
            [xclip, "-selection", "clipboard", "-in"],
            input=payload,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
            check=False,
        )
        return res.returncode == 0

    xsel = shutil.which("xsel")
    if xsel:
        res = subprocess.run(
            [xsel, "--clipboard", "--input"],
            input=payload,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
            check=False,
        )
        return res.returncode == 0

    return False


def get_active_window_classes() -> list[str]:
    """Query active X11 window WM_CLASS strings using xdotool + xprop."""
    xdotool = shutil.which("xdotool")
    xprop = shutil.which("xprop")
    if not xdotool or not xprop:
        return []
    win_res = subprocess.run(
        [xdotool, "getactivewindow"],
        capture_output=True,
        text=True,
        timeout=2,
        check=False,
    )
    wid = win_res.stdout.strip()
    if win_res.returncode != 0 or not wid:
        return []
    prop_res = subprocess.run(
        [xprop, "-id", wid, "WM_CLASS"],
        capture_output=True,
        text=True,
        timeout=2,
        check=False,
    )
    if prop_res.returncode != 0:
        return []
    return parse_xprop_wm_class(prop_res.stdout)


def inject_text(
    text: str,
    *,
    auto_paste: bool = True,
    restore_clipboard: bool = False,
    paste_delay_ms: int = 80,
) -> bool:
    """Copy text to clipboard and optionally paste into the focused X11 window.

    Returns True if paste keystroke was dispatched, False if only clipboard copy occurred.
    """
    previous_clip = read_clipboard() if restore_clipboard else None
    copied = copy_to_clipboard(text)
    if not copied:
        return False

    if not auto_paste:
        return False

    xdotool = shutil.which("xdotool")
    if not xdotool:
        return False

    window_classes = get_active_window_classes()
    shortcut = paste_shortcut_for_class(window_classes)
    if paste_delay_ms > 0:
        time.sleep(paste_delay_ms / 1000.0)

    res = subprocess.run(
        [xdotool, "key", "--clearmodifiers", shortcut],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=3,
        check=False,
    )

    if restore_clipboard and previous_clip is not None:
        time.sleep(0.15)
        copy_to_clipboard(previous_clip)

    return res.returncode == 0


def notify(title: str, body: str = "", *, enabled: bool = True, timeout_ms: int = 2200) -> None:
    """Show a single-slot replaceable desktop notification via notify-send."""
    if not enabled:
        return
    ns = shutil.which("notify-send")
    if not ns:
        return
    try:
        subprocess.Popen(
            [
                ns,
                "-h",
                "string:x-canonical-private-synchronous:voice-dictate",
                "-t",
                str(timeout_ms),
                title,
                body,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


def play_cue(kind: str, *, enabled: bool = True) -> None:
    """Play a subtle non-blocking system sound cue if paplay and theme sound exist."""
    if not enabled:
        return
    paplay = shutil.which("paplay")
    if not paplay:
        return
    for candidate in SOUND_FILES.get(kind, []):
        if Path(candidate).is_file():
            try:
                subprocess.Popen(
                    [paplay, candidate],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass
            return
