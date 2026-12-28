"""Optional local speaker diarization through NVIDIA NeMo-Speech.cpp.

The runtime and model are installed separately. No network API is called by Voxa;
the CLI may download its public model on first use according to its own setup.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DiarizationTurn:
    start_seconds: float
    end_seconds: float
    speaker_id: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DiarizationResult:
    status: str
    backend: str
    model: str | None
    turns: tuple[DiarizationTurn, ...] = ()
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "backend": self.backend,
            "model": self.model,
            "turns": [turn.to_dict() for turn in self.turns],
            "error": self.error,
        }


def parse_rttm(content: str) -> tuple[DiarizationTurn, ...]:
    """Parse standard RTTM SPEAKER records into timestamped turns."""
    turns: list[DiarizationTurn] = []
    for line_number, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if fields[0].upper() != "SPEAKER":
            continue
        if len(fields) < 8:
            raise ValueError(f"Malformed RTTM SPEAKER record on line {line_number}.")
        try:
            start = float(fields[3])
            duration = float(fields[4])
        except ValueError as exc:
            raise ValueError(f"Invalid RTTM timing on line {line_number}.") from exc
        speaker = fields[7]
        if not speaker or start < 0 or duration <= 0:
            continue
        turns.append(DiarizationTurn(start, start + duration, speaker))
    return tuple(sorted(turns, key=lambda turn: (turn.start_seconds, turn.end_seconds, turn.speaker_id)))


def diarize_audio(
    audio_path: str | Path,
    output_dir: str | Path,
    *,
    executable: str | None = None,
    model: str | None = None,
    timeout_seconds: int | None = None,
) -> DiarizationResult:
    """Run local NeMo-Speech.cpp diarization, returning honest availability states."""
    cli = executable or os.getenv("VOXA_DIARIZATION_EXECUTABLE", "nemo-speech")
    resolved_cli = shutil.which(cli)
    selected_model = model or os.getenv("VOXA_DIARIZATION_MODEL", "nvidia/Nemotron-3-Diarization")
    if resolved_cli is None:
        return DiarizationResult(
            status="unavailable", backend="nemo_speech_cpp",
            model=selected_model, error=f"Executable not found: {cli}",
        )

    audio = Path(audio_path).expanduser()
    if not audio.is_file():
        return DiarizationResult(
            status="failed", backend="nemo_speech_cpp",
            model=selected_model, error="Audio file does not exist.",
        )
    destination = Path(output_dir).expanduser()
    try:
        destination.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return DiarizationResult(
            status="failed", backend="nemo_speech_cpp",
            model=selected_model, error=f"Output directory is not writable: {exc}",
        )

    rttm_path = destination / "diarization.rttm"
    rttm_path.unlink(missing_ok=True)
    command = [resolved_cli, "diarize", str(audio), "--format", "rttm", "--output", str(rttm_path)]
    if selected_model:
        command.extend(["--model", selected_model])
    timeout = timeout_seconds or int(os.getenv("VOXA_DIARIZATION_TIMEOUT_SECONDS", "1800"))
    try:
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return DiarizationResult(
            status="failed", backend="nemo_speech_cpp",
            model=selected_model, error=f"Diarization timed out after {timeout} seconds.",
        )
    except OSError as exc:
        return DiarizationResult(
            status="failed", backend="nemo_speech_cpp",
            model=selected_model, error=f"Could not start diarization runtime: {exc}",
        )

    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()[-1200:]
        return DiarizationResult(
            status="failed", backend="nemo_speech_cpp", model=selected_model,
            error=detail or f"Diarization runtime exited with code {completed.returncode}.",
        )
    if not rttm_path.is_file():
        return DiarizationResult(
            status="failed", backend="nemo_speech_cpp", model=selected_model,
            error="Runtime completed without producing an RTTM file.",
        )
    try:
        turns = parse_rttm(rttm_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        return DiarizationResult(
            status="failed", backend="nemo_speech_cpp", model=selected_model,
            error=f"Could not parse RTTM output: {exc}",
        )
    return DiarizationResult(
        status="completed", backend="nemo_speech_cpp",
        model=selected_model, turns=turns,
    )
