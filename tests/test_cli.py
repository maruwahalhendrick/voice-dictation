import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from voice_dictation.cli import (
    append_history,
    cmd_add,
    cmd_context,
    cmd_fix,
    cmd_test_file,
    cmd_toggle,
)
from voice_dictation.config import load_corrections, load_glossary
from voice_dictation.transcriber import TranscriptResult


class TestCLI(unittest.TestCase):
    def test_append_history_writes_valid_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            res = TranscriptResult(
                text="Bro cek repo NeuralKats.",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                elapsed_sec=1.23,
            )
            append_history(res, duration_sec=3.4, state_dir=state_dir)
            lines = (state_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            row = json.loads(lines[0])
            self.assertEqual(row["provider"], "gemini")
            self.assertEqual(row["text"], "Bro cek repo NeuralKats.")

    def test_toggle_starts_recording_when_idle(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "cfg"
            state_dir = Path(tmp) / "state"
            with patch("voice_dictation.cli.toggle_lock"), \
                 patch("voice_dictation.cli.is_recording", return_value=False), \
                 patch("voice_dictation.cli.start_recording") as mock_start, \
                 patch("voice_dictation.cli.notify") as mock_notify, \
                 patch("voice_dictation.cli.play_cue"):
                rc = cmd_toggle(config_dir=cfg_dir, state_dir=state_dir)
                self.assertEqual(rc, 0)
                mock_start.assert_called_once()
                self.assertTrue(mock_notify.called)

    def test_toggle_stops_transcribes_and_injects_when_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "cfg"
            state_dir = Path(tmp) / "state"
            fake_wav = Path(tmp) / "last.wav"
            fake_wav.write_bytes(b"RIFF" + b"\x00" * 200)
            fake_res = TranscriptResult(
                text="Halo bro.",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                elapsed_sec=1.1,
            )
            with patch("voice_dictation.cli.toggle_lock"), \
                 patch("voice_dictation.cli.is_recording", return_value=True), \
                 patch("voice_dictation.cli.stop_recording", return_value=(fake_wav, 2.5)), \
                 patch("voice_dictation.cli.transcribe_audio", return_value=fake_res), \
                 patch("voice_dictation.cli.inject_text", return_value=True) as mock_inject, \
                 patch("voice_dictation.cli.notify"), \
                 patch("voice_dictation.cli.play_cue"):
                rc = cmd_toggle(config_dir=cfg_dir, state_dir=state_dir)
                self.assertEqual(rc, 0)
                mock_inject.assert_called_once()
                self.assertTrue((state_dir / "history.jsonl").exists())

    def test_cli_add_fix_and_context_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "cfg"
            state_dir = Path(tmp) / "state"
            self.assertEqual(cmd_add(["Katsyaa", "Cinnamon"], config_dir=cfg_dir), 0)
            self.assertIn("Katsyaa", load_glossary(config_dir=cfg_dir))

            self.assertEqual(cmd_fix("kapersky", "Katsyaa", config_dir=cfg_dir), 0)
            self.assertEqual(load_corrections(config_dir=cfg_dir)["kapersky"], "Katsyaa")

            with patch(
                "voice_dictation.context.capture_active_window_context",
                return_value=("Gnome-terminal", "agy", "katsyaa-desktop", ["Katsyaa"]),
            ):
                self.assertEqual(cmd_context(refresh=True, config_dir=cfg_dir, state_dir=state_dir), 0)


if __name__ == "__main__":
    unittest.main()
