"""Audio recording lifecycle management (16kHz mono PCM WAV, lockfile, stale PID recovery)."""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Iterator

DEFAULT_LOCK_PATH = Path("/tmp/voice-dictate.lock")
DEFAULT_STATE_PATH = Path("/tmp/voice-dictate.state.json")
DEFAULT_LAST_AUDIO_PATH = Path("/tmp/voice-dictate-last.wav")
DEFAULT_AUDIO_DIR = Path("/tmp")


class RecorderError(RuntimeError):
    """Base error for audio recording failures."""


class RecordingTooShortError(RecorderError):
    """Raised when recorded duration is below the minimum threshold."""


@dataclasses.dataclass
class RecordingState:
    pid: int
    audio_path: str
    started_at: float
    vision: bool = False


@contextlib.contextmanager
def toggle_lock(lock_path: Path = DEFAULT_LOCK_PATH) -> Iterator[None]:
    """Acquire an exclusive non-blocking lock to prevent rapid double-toggle races."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RecorderError("Voice dictation toggle already in progress") from exc
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def build_record_command(
    output_path: Path,
    sample_rate: int = 16000,
    channels: int = 1,
    max_duration_sec: int = 300,
) -> list[str]:
    """Build capture command for 16kHz mono PCM WAV using ffmpeg, pw-record, or arecord."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "pulse",
            "-i",
            "default",
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate),
            "-af",
            "highpass=f=80",
            "-c:a",
            "pcm_s16le",
            "-t",
            str(max_duration_sec),
            str(output_path),
        ]

    pw_record = shutil.which("pw-record")
    if pw_record:
        return [
            pw_record,
            "--rate",
            str(sample_rate),
            "--channels",
            str(channels),
            "--format",
            "s16",
            str(output_path),
        ]

    arecord = shutil.which("arecord")
    if arecord:
        return [
            arecord,
            "-q",
            "-f",
            "S16_LE",
            "-r",
            str(sample_rate),
            "-c",
            str(channels),
            "-d",
            str(max_duration_sec),
            str(output_path),
        ]

    raise RecorderError("No audio recorder found (need ffmpeg, pw-record, or arecord)")


def read_state(state_path: Path = DEFAULT_STATE_PATH) -> RecordingState | None:
    if not state_path.exists():
        return None
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        return RecordingState(
            pid=int(raw["pid"]),
            audio_path=str(raw["audio_path"]),
            started_at=float(raw["started_at"]),
            vision=bool(raw.get("vision", False)),
        )
    except Exception:
        state_path.unlink(missing_ok=True)
        return None


def is_recording(state_path: Path = DEFAULT_STATE_PATH) -> bool:
    """Return True if an active recording process is running; clean up stale state automatically."""
    state = read_state(state_path)
    if state is None:
        return False
    if not _is_pid_alive(state.pid):
        state_path.unlink(missing_ok=True)
        return False
    return True


def start_recording(
    sample_rate: int = 16000,
    channels: int = 1,
    max_duration_sec: int = 300,
    vision: bool = False,
    state_path: Path = DEFAULT_STATE_PATH,
    audio_dir: Path = DEFAULT_AUDIO_DIR,
) -> RecordingState:
    """Launch detached audio recording subprocess and persist active state."""
    if is_recording(state_path=state_path):
        raise RecorderError("Recording already active")

    audio_dir.mkdir(parents=True, exist_ok=True)
    audio_path = audio_dir / f"voice-dictate-{int(time.time() * 1000)}.wav"
    cmd = build_record_command(
        output_path=audio_path,
        sample_rate=sample_rate,
        channels=channels,
        max_duration_sec=max_duration_sec,
    )

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    state = RecordingState(
        pid=proc.pid,
        audio_path=str(audio_path),
        started_at=time.time(),
        vision=bool(vision),
    )
    state_path.write_text(json.dumps(dataclasses.asdict(state)), encoding="utf-8")
    return state


def stop_recording(
    state_path: Path = DEFAULT_STATE_PATH,
    last_audio_path: Path = DEFAULT_LAST_AUDIO_PATH,
    min_duration_sec: float = 0.4,
) -> tuple[Path, float]:
    """Stop active recorder cleanly, validate duration, and move WAV to last_audio_path."""
    state = read_state(state_path)
    if state is None:
        raise RecorderError("No active recording to stop")

    duration = max(0.0, time.time() - state.started_at)
    pid = state.pid
    audio_path = Path(state.audio_path)

    if _is_pid_alive(pid):
        try:
            os.kill(pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and _is_pid_alive(pid):
            time.sleep(0.04)
        if _is_pid_alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            time.sleep(0.1)

    state_path.unlink(missing_ok=True)

    if duration < min_duration_sec:
        audio_path.unlink(missing_ok=True)
        raise RecordingTooShortError(f"Recording too short ({duration:.2f}s < {min_duration_sec:.2f}s)")

    if not audio_path.is_file() or audio_path.stat().st_size < 64:
        audio_path.unlink(missing_ok=True)
        raise RecorderError("Captured audio file is missing or empty")

    last_audio_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(audio_path), str(last_audio_path))
    return last_audio_path, duration
