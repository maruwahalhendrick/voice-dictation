import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from voice_dictation.vision import (
    VisionCaptureResult,
    capture_active_window_jpeg,
    clamp_geometry,
    is_sensitive_window,
    parse_window_geometry,
)


class TestVision(unittest.TestCase):
    def test_sensitive_window_blocklist_blocks_secrets_and_allows_normal_apps(self):
        self.assertEqual(is_sensitive_window("keepassxc", "Vault.kdbx"), "keepass")
        self.assertEqual(is_sensitive_window("Code", ".env - voice-dictation"), ".env")
        self.assertEqual(is_sensitive_window("Google-chrome", "Gmail (Incognito)"), "incognito")
        self.assertIsNone(is_sensitive_window("Gnome-terminal", "marwhal@E430: ~/katsyaa-desktop"))

    def test_parse_and_clamp_window_geometry(self):
        sample = "WINDOW=12345\nX=-20\nY=10\nWIDTH=1400\nHEIGHT=780\nSCREEN=0\n"
        geom = parse_window_geometry(sample)
        self.assertEqual(geom, (-20, 10, 1400, 780))
        self.assertEqual(clamp_geometry(*geom, 1366, 768), (0, 10, 1366, 758))

    def test_capture_skips_sensitive_window_without_creating_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = capture_active_window_jpeg(
                app_class="Code",
                window_title="editing .env file",
                out_dir=Path(tmp),
            )
            self.assertIsNone(res.image_path)
            self.assertEqual(res.skipped_reason, "sensitive:.env")
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_capture_and_cleanup_removes_temp_jpeg(self):
        with tempfile.TemporaryDirectory() as tmp:
            def fake_grab(out_jpg: Path, **kw) -> bool:
                out_jpg.write_bytes(b"\xff\xd8\xff\xd9")
                return True

            with patch.dict(os.environ, {"DISPLAY": ":0"}, clear=False), patch(
                "voice_dictation.vision._capture_via_ffmpeg_x11grab", side_effect=fake_grab
            ):
                res = capture_active_window_jpeg(
                    app_class="Gnome-terminal",
                    window_title="Katsyaa workspace",
                    out_dir=Path(tmp),
                )
            self.assertIsNotNone(res.image_path)
            self.assertTrue(res.image_path.is_file())
            self.assertEqual(res.size_bytes, 4)
            res.cleanup()
            self.assertFalse(res.image_path.exists())


if __name__ == "__main__":
    unittest.main()
