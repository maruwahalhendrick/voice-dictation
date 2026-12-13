import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from voice_dictation.recorder import (
    RecordingState,
    RecordingTooShortError,
    build_record_command,
    is_recording,
    start_recording,
    stop_recording,
)


class TestRecorder(unittest.TestCase):
    def test_build_record_command_prefers_ffmpeg_or_pw_record(self):
        out = Path("/tmp/test.wav")
        with patch("shutil.which", side_effect=lambda x: "/usr/bin/ffmpeg" if x == "ffmpeg" else None):
            cmd = build_record_command(out, sample_rate=16000, channels=1, max_duration_sec=120)
            self.assertEqual(cmd[0], "/usr/bin/ffmpeg")
            self.assertIn("16000", cmd)
            self.assertIn(str(out), cmd)

        with patch("shutil.which", side_effect=lambda x: "/usr/bin/pw-record" if x == "pw-record" else None):
            cmd = build_record_command(out, sample_rate=16000, channels=1, max_duration_sec=120)
            self.assertEqual(cmd[0], "/usr/bin/pw-record")
            self.assertIn(str(out), cmd)

    def test_start_and_stop_recording_lifecycle_and_last_audio_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            last_audio = Path(tmp) / "last.wav"
            fake_proc = MagicMock()
            fake_proc.pid = 999991

            with patch("voice_dictation.recorder.build_record_command", return_value=["ffmpeg", "out"]), \
                 patch("subprocess.Popen", return_value=fake_proc):
                state = start_recording(state_path=state_path, audio_dir=Path(tmp))
                self.assertEqual(state.pid, 999991)
                self.assertTrue(state_path.exists())
                # Create fake audio bytes and backdate started_at by 1.2s
                Path(state.audio_path).write_bytes(b"RIFF" + b"\x00" * 1000)
                raw = json.loads(state_path.read_text())
                raw["started_at"] = time.time() - 1.2
                state_path.write_text(json.dumps(raw))

            with patch("voice_dictation.recorder._is_pid_alive", side_effect=[True, False, False]), \
                 patch("os.kill") as mock_kill:
                audio_path, duration = stop_recording(
                    state_path=state_path,
                    last_audio_path=last_audio,
                    min_duration_sec=0.4,
                )
                self.assertTrue(mock_kill.called)
                self.assertFalse(state_path.exists())
                self.assertTrue(last_audio.exists())
                self.assertGreaterEqual(duration, 1.0)
                self.assertEqual(audio_path, last_audio)

    def test_stale_pid_is_cleaned_automatically(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            state_path.write_text(
                json.dumps({"pid": 999999, "audio_path": "/tmp/nonexistent.wav", "started_at": 1.0})
            )
            with patch("voice_dictation.recorder._is_pid_alive", return_value=False):
                self.assertFalse(is_recording(state_path=state_path))
                self.assertFalse(state_path.exists())

    def test_min_duration_raises_and_cleans_temp_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            audio_file = Path(tmp) / "short.wav"
            audio_file.write_bytes(b"RIFF" + b"\x00" * 100)
            state_path.write_text(
                json.dumps({"pid": 999992, "audio_path": str(audio_file), "started_at": time.time() - 0.1})
            )
            with patch("voice_dictation.recorder._is_pid_alive", return_value=False):
                with self.assertRaises(RecordingTooShortError):
                    stop_recording(
                        state_path=state_path,
                        last_audio_path=Path(tmp) / "last.wav",
                        min_duration_sec=0.4,
                    )
                self.assertFalse(audio_file.exists())
                self.assertFalse(state_path.exists())


if __name__ == "__main__":
    unittest.main()
