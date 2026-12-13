import unittest
from unittest.mock import MagicMock, patch

from voice_dictation.injector import (
    copy_to_clipboard,
    inject_text,
    is_terminal_window,
    paste_shortcut_for_class,
)


class TestInjector(unittest.TestCase):
    def test_terminal_window_detection(self):
        self.assertTrue(is_terminal_window("Gnome-terminal"))
        self.assertTrue(is_terminal_window("kitty"))
        self.assertTrue(is_terminal_window("Alacritty"))
        self.assertFalse(is_terminal_window("Google-chrome"))
        self.assertFalse(is_terminal_window("Code"))
        self.assertFalse(is_terminal_window(""))

    def test_paste_shortcut_selection(self):
        self.assertEqual(paste_shortcut_for_class("Gnome-terminal"), "ctrl+shift+v")
        self.assertEqual(paste_shortcut_for_class("Google-chrome"), "ctrl+v")

    def test_copy_to_clipboard_uses_xclip(self):
        fake_proc = MagicMock()
        fake_proc.returncode = 0
        with patch("shutil.which", side_effect=lambda x: "/usr/bin/xclip" if x == "xclip" else None), \
             patch("subprocess.run", return_value=fake_proc) as mock_run:
            ok = copy_to_clipboard("Halo bro")
            self.assertTrue(ok)
            args = mock_run.call_args[0][0]
            self.assertEqual(args[0], "/usr/bin/xclip")
            self.assertEqual(mock_run.call_args[1]["input"], b"Halo bro")

    def test_inject_text_sends_terminal_paste_when_terminal_active(self):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            m = MagicMock()
            m.returncode = 0
            if "getwindowclassname" in cmd:
                m.stdout = "Gnome-terminal\n"
            else:
                m.stdout = ""
            return m

        with patch("voice_dictation.injector.copy_to_clipboard", return_value=True), \
             patch("shutil.which", side_effect=lambda x: f"/usr/bin/{x}" if x in ("xdotool", "xclip") else None), \
             patch("subprocess.run", side_effect=fake_run), \
             patch("time.sleep"):
            pasted = inject_text("Bro tes terminal", auto_paste=True, paste_delay_ms=10)
            self.assertTrue(pasted)
            self.assertTrue(any("ctrl+shift+v" in c for c in calls))

    def test_inject_text_degrades_gracefully_when_xdotool_missing(self):
        with patch("voice_dictation.injector.copy_to_clipboard", return_value=True), \
             patch("shutil.which", return_value=None):
            pasted = inject_text("Teks aman di clipboard", auto_paste=True)
            self.assertFalse(pasted)


if __name__ == "__main__":
    unittest.main()
