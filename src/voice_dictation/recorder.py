"""Audio recording lifecycle (16kHz mono PCM WAV, flock, atomic state, monotonic duration, PID safety)."""

from __future__ import annotations

import contextlib, dataclasses, fcntl, json, os, shutil, signal, subprocess, tempfile, time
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
    started_mono: float | None = None
    proc_starttime: str = ""


@contextlib.contextmanager
def toggle_lock(lock_path: Path = DEFAULT_LOCK_PATH) -> Iterator[None]:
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


def _proc_starttime(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="ignore").rsplit(")", 1)[1].split()[19]
    except Exception:
        return ""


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


def _write_state_atomic(state_path: Path, state: RecordingState) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".vd-state-", dir=str(state_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(dataclasses.asdict(state), fh)
        os.replace(tmp, state_path)
    except Exception:
        Path(tmp).unlink(missing_ok=True)
        raise


def build_record_command(output_path: Path, sample_rate: int = 16000, channels: int = 1, max_duration_sec: int = 300) -> list[str]:
    sr, ch, dur, out = str(sample_rate), str(channels), str(max_duration_sec), str(output_path)
    for name, fn in (
        ("ffmpeg", lambda b: [b, "-y", "-loglevel", "error", "-f", "pulse", "-i", "default", "-ac", ch, "-ar", sr, "-af", "highpass=f=80", "-c:a", "pcm_s16le", "-t", dur, out]),
        ("pw-record", lambda b: [b, "--rate", sr, "--channels", ch, "--format", "s16", out]),
        ("arecord", lambda b: [b, "-q", "-f", "S16_LE", "-r", sr, "-c", ch, "-d", dur, out]),
    ):
        if bin_path := shutil.which(name):
            return fn(bin_path)
    raise RecorderError("No audio recorder found (need ffmpeg, pw-record, or arecord)")


def read_state(state_path: Path = DEFAULT_STATE_PATH) -> RecordingState | None:
    if not state_path.exists():
        return None
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        mono = raw.get("started_mono")
        return RecordingState(int(raw["pid"]), str(raw["audio_path"]), float(raw["started_at"]), bool(raw.get("vision", False)), float(mono) if mono is not None else None, str(raw.get("proc_starttime", "")))
    except Exception:
        state_path.unlink(missing_ok=True)
        return None


def is_recording(state_path: Path = DEFAULT_STATE_PATH) -> bool:
    if (state := read_state(state_path)) is None:
        return False
    if not _is_pid_alive(state.pid) or (state.proc_starttime and (cur := _proc_starttime(state.pid)) and cur != state.proc_starttime):
        state_path.unlink(missing_ok=True)
        return False
    return True


def start_recording(sample_rate: int = 16000, channels: int = 1, max_duration_sec: int = 300, vision: bool = False, state_path: Path = DEFAULT_STATE_PATH, audio_dir: Path = DEFAULT_AUDIO_DIR) -> RecordingState:
    if is_recording(state_path=state_path):
        raise RecorderError("Recording already active")
    audio_dir.mkdir(parents=True, exist_ok=True)
    audio_path = audio_dir / f"voice-dictate-{time.monotonic_ns()}.wav"
    cmd = build_record_command(audio_path, sample_rate=sample_rate, channels=channels, max_duration_sec=max_duration_sec)
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    state = RecordingState(proc.pid, str(audio_path), time.time(), bool(vision), time.monotonic(), _proc_starttime(proc.pid))
    _write_state_atomic(state_path, state)
    return state


def stop_recording(state_path: Path = DEFAULT_STATE_PATH, last_audio_path: Path = DEFAULT_LAST_AUDIO_PATH, min_duration_sec: float = 0.4) -> tuple[Path, float]:
    if (state := read_state(state_path)) is None:
        raise RecorderError("No active recording to stop")
    wall_dur = time.time() - state.started_at
    mono_dur = (time.monotonic() - state.started_mono) if state.started_mono is not None else wall_dur
    duration, pid, audio_path = max(0.0, mono_dur, wall_dur), state.pid, Path(state.audio_path)

    same_proc = not state.proc_starttime or _proc_starttime(pid) in ("", state.proc_starttime)
    if same_proc and _is_pid_alive(pid):
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGINT)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and _is_pid_alive(pid):
            time.sleep(0.04)
        if _is_pid_alive(pid):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGTERM)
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
