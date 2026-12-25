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
    cmd_history,
    cmd_learn,
    cmd_sync_defaults,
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

    def test_toggle_vision_mode_passes_image_and_cleans_up_temp_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "cfg"
            state_dir = Path(tmp) / "state"
            fake_wav = Path(tmp) / "last.wav"
            fake_wav.write_bytes(b"RIFF" + b"\x00" * 200)
            fake_jpg = Path(tmp) / "vd-vision-test.jpg"
            fake_jpg.write_bytes(b"\xff\xd8\xff\xd9")
            fake_res = TranscriptResult(
                text="Cek Katsyaa di tab ini.",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                elapsed_sec=2.1,
            )
            from voice_dictation.recorder import RecordingState
            from voice_dictation.vision import VisionCaptureResult

            fake_cap = VisionCaptureResult(image_path=fake_jpg, size_bytes=4, elapsed_ms=42.0)
            with patch("voice_dictation.cli.toggle_lock"), \
                 patch("voice_dictation.cli.is_recording", return_value=True), \
                 patch("voice_dictation.cli.read_state", return_value=RecordingState(123, str(fake_wav), 1.0, vision=True)), \
                 patch("voice_dictation.cli.stop_recording", return_value=(fake_wav, 3.0)), \
                 patch("voice_dictation.cli._capture_vision_if_requested", return_value=fake_cap), \
                 patch("voice_dictation.cli.transcribe_audio", return_value=fake_res) as mock_tr, \
                 patch("voice_dictation.cli.inject_text", return_value=True), \
                 patch("voice_dictation.cli.notify"), \
                 patch("voice_dictation.cli.play_cue"):
                # Even if user stops with normal Super+V (vision=False), started vision=True is honored!
                rc = cmd_toggle(config_dir=cfg_dir, state_dir=state_dir, vision=False)
                self.assertEqual(rc, 0)
                self.assertEqual(mock_tr.call_args.kwargs["image_path"], fake_jpg)
                self.assertFalse(fake_jpg.exists())

    def test_cli_history_and_learn_apply(self):
        from voice_dictation.learner import CorrectionSuggestion, LearnSuggestions

        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "cfg"
            state_dir = Path(tmp) / "state"
            append_history(
                TranscriptResult("Cek atling sekarang.", "gemini", "gemini-3.5-transcribe", 1.5),
                duration_sec=4.0,
                state_dir=state_dir,
                app_class="Gnome-terminal",
            )
            self.assertEqual(cmd_history(limit=5, state_dir=state_dir), 0)

            fake_sug = LearnSuggestions(
                new_terms=["Edlink"],
                corrections=[CorrectionSuggestion("atling", "Edlink", "phonetic")],
                summary="Ketemu atling -> Edlink.",
                analyzed_count=1,
                elapsed_sec=0.8,
            )
            with patch("voice_dictation.cli.analyze_history", return_value=fake_sug):
                self.assertEqual(
                    cmd_learn(limit=10, apply_all=True, config_dir=cfg_dir, state_dir=state_dir),
                    0,
                )
            self.assertEqual(load_corrections(config_dir=cfg_dir)["atling"], "Edlink")

    def test_cli_sync_defaults_and_history_cleanup_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "cfg"
            state_dir = Path(tmp) / "state"
            self.assertEqual(cmd_sync_defaults(config_dir=cfg_dir), 0)
            self.assertEqual(load_corrections(config_dir=cfg_dir)["linktree"], "Lynk.id")
            append_history(
                TranscriptResult("Lu cek di reponya.", "gemini", "gemini-3.5-transcribe", 1.8, raw_text="Ee lu cek di di repoya.", cleanup_used=True, asr_sec=1.1, cleanup_sec=0.7, cleanup_changed=True),
                duration_sec=5.0,
                state_dir=state_dir,
            )
            row = json.loads((state_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertTrue(row["cleanup_used"])
            self.assertTrue(row["cleanup_changed"])
            self.assertEqual(row["asr_sec"], 1.1)
            self.assertEqual(row["cleanup_sec"], 0.7)
            self.assertEqual(row["raw_text"], "Ee lu cek di di repoya.")

    def test_prepare_vocabulary_caps_prompt_terms_and_prioritizes_window(self):
        from voice_dictation.cli import _prepare_vocabulary
        from voice_dictation.config import DEFAULT_CONFIG
        from voice_dictation.context import DictationContext

        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "cfg"
            state_dir = Path(tmp) / "state"
            fake_ctx = DictationContext("HMW", "Gnome-terminal", "hmw-stuff", ["HMW", "Stuff"], 1.0, window_terms=["CustomWinTerm"])
            with patch("voice_dictation.cli.gather_context", return_value=fake_ctx):
                terms, _, _, _ = _prepare_vocabulary(DEFAULT_CONFIG, config_dir=cfg_dir, state_dir=state_dir, include_window=True)
            self.assertLessEqual(len(terms), DEFAULT_CONFIG["context"]["max_prompt_terms"])
            self.assertEqual(terms[0], "CustomWinTerm")
            self.assertIn("Maruwahal Hendrick", terms)


if __name__ == "__main__":
    unittest.main()
