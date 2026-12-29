"""Audio post-processing helpers: pitch shifting, speed control, normalization, and export.

Supports FFmpeg (preferred for studio-grade pitch-preserving tempo & pitch shifting),
with a graceful fallback to ``pydub`` / pure-NumPy resampling when FFmpeg is unavailable.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


def ffmpeg_available() -> bool:
    """Return True if the ``ffmpeg`` binary is available on PATH."""
    return shutil.which("ffmpeg") is not None


def _build_atempo_chain(factor: float) -> list[str]:
    """Build FFmpeg ``atempo`` filter stages (each stage supports 0.5 .. 2.0)."""
    if factor <= 0:
        raise ValueError(f"Tempo factor must be > 0, got {factor}")
    stages: list[str] = []
    remaining = float(factor)
    while remaining > 2.0:
        stages.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        stages.append("atempo=0.5")
        remaining /= 0.5
    if abs(remaining - 1.0) > 1e-3 or not stages:
        stages.append(f"atempo={remaining:.6f}")
    return stages


def build_ffmpeg_filter(
    sample_rate: int,
    *,
    pitch_semitones: float = 0.0,
    speed: float = 1.0,
    loudness_norm: bool = False,
) -> str:
    """Construct an FFmpeg ``-af`` filter graph for pitch, speed, and loudness tuning."""
    filters: list[str] = []

    pitch_factor = 2.0 ** (pitch_semitones / 12.0)
    needs_pitch = abs(pitch_semitones) > 1e-3
    needs_speed = abs(speed - 1.0) > 1e-3

    if needs_pitch:
        # Classic high-compatibility FFmpeg pitch shift without requiring librubberband:
        # shift rate by pitch_factor, resample back to sample_rate, then compensate tempo.
        new_rate = max(1000, int(round(sample_rate * pitch_factor)))
        filters.append(f"asetrate={new_rate}")
        filters.append(f"aresample={sample_rate}")
        compensated_tempo = speed / pitch_factor
        filters.extend(_build_atempo_chain(compensated_tempo))
    elif needs_speed:
        filters.extend(_build_atempo_chain(speed))

    if loudness_norm:
        filters.append("loudnorm=I=-16:TP=-1.5:LRA=11")

    return ",".join(filters)


def _apply_via_ffmpeg(
    wav: np.ndarray,
    sample_rate: int,
    *,
    pitch_semitones: float = 0.0,
    speed: float = 1.0,
    loudness_norm: bool = False,
) -> tuple[np.ndarray, int]:
    """Process audio through FFmpeg using temporary WAV files."""
    af_filter = build_ffmpeg_filter(
        sample_rate,
        pitch_semitones=pitch_semitones,
        speed=speed,
        loudness_norm=loudness_norm,
    )
    if not af_filter:
        return wav, sample_rate

    with tempfile.TemporaryDirectory(prefix="khmer_voice_") as tmpdir:
        in_path = Path(tmpdir) / "in.wav"
        out_path = Path(tmpdir) / "out.wav"
        sf.write(str(in_path), wav, sample_rate, subtype="PCM_16")

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(in_path),
            "-af",
            af_filter,
            "-ar",
            str(sample_rate),
            str(out_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg audio processing failed: {result.stderr.strip()}")

        processed, out_sr = sf.read(str(out_path), dtype="float32", always_2d=False)
        return np.asarray(processed, dtype=np.float32), int(out_sr)


def _apply_via_numpy_fallback(
    wav: np.ndarray,
    sample_rate: int,
    *,
    pitch_semitones: float = 0.0,
    speed: float = 1.0,
    loudness_norm: bool = False,
) -> tuple[np.ndarray, int]:
    """Fallback linear resampling when FFmpeg is not installed.

    Note: Without FFmpeg, pitch and speed are coupled during simple resampling.
    Install FFmpeg for independent high-quality pitch and speed control.
    """
    audio = np.asarray(wav, dtype=np.float32)
    if audio.size == 0:
        return audio, sample_rate

    if abs(pitch_semitones) > 1e-3 or abs(speed - 1.0) > 1e-3:
        logger.warning(
            "FFmpeg not found on PATH; using NumPy resampling fallback "
            "(pitch and speed cannot be decoupled cleanly without FFmpeg)."
        )
        pitch_factor = 2.0 ** (pitch_semitones / 12.0)
        rate_ratio = max(0.25, min(4.0, float(speed) * float(pitch_factor)))
        new_length = max(1, int(round(audio.shape[0] / rate_ratio)))
        old_idx = np.linspace(0.0, 1.0, num=audio.shape[0], endpoint=True)
        new_idx = np.linspace(0.0, 1.0, num=new_length, endpoint=True)
        if audio.ndim == 1:
            audio = np.interp(new_idx, old_idx, audio).astype(np.float32)
        else:
            channels = [
                np.interp(new_idx, old_idx, audio[:, ch]).astype(np.float32)
                for ch in range(audio.shape[1])
            ]
            audio = np.stack(channels, axis=1)

    if loudness_norm:
        peak = float(np.max(np.abs(audio)))
        if peak > 1e-6:
            target_peak = 0.891  # approx -1 dBFS
            audio = audio * (target_peak / peak)

    return np.clip(audio, -1.0, 1.0).astype(np.float32), sample_rate


def apply_audio_effects(
    wav: np.ndarray,
    sample_rate: int,
    *,
    pitch_semitones: float = 0.0,
    speed: float = 1.0,
    loudness_norm: bool = False,
) -> tuple[np.ndarray, int]:
    """Apply optional pitch shift, speed change, and loudness normalization.

    Args:
        wav: Mono (``[N]``) or multi-channel (``[N, C]``) float waveform in ``[-1, 1]``.
        sample_rate: Sample rate in Hz.
        pitch_semitones: Semitone shift (negative = deeper/heavier, positive = lighter/brighter).
            Typical range: ``-6.0`` to ``+6.0`` (allowed: ``-12.0`` to ``+12.0``).
        speed: Playback speed multiplier (``0.5`` = half speed, ``1.0`` = normal, ``2.0`` = double).
        loudness_norm: If True, normalize perceived loudness (``loudnorm`` via FFmpeg or peak norm).

    Returns:
        Tuple of ``(processed_wav_float32, sample_rate)``.
    """
    if not (-12.0 <= pitch_semitones <= 12.0):
        raise ValueError(f"pitch_semitones must be between -12 and 12, got {pitch_semitones}")
    if not (0.25 <= speed <= 4.0):
        raise ValueError(f"speed must be between 0.25 and 4.0, got {speed}")

    audio = np.asarray(wav, dtype=np.float32)
    needs_processing = (
        abs(pitch_semitones) > 1e-3 or abs(speed - 1.0) > 1e-3 or loudness_norm
    )
    if not needs_processing:
        return audio, sample_rate

    if ffmpeg_available():
        return _apply_via_ffmpeg(
            audio,
            sample_rate,
            pitch_semitones=pitch_semitones,
            speed=speed,
            loudness_norm=loudness_norm,
        )

    return _apply_via_numpy_fallback(
        audio,
        sample_rate,
        pitch_semitones=pitch_semitones,
        speed=speed,
        loudness_norm=loudness_norm,
    )


def save_audio(
    wav: np.ndarray,
    sample_rate: int,
    output_path: Path | str,
    *,
    output_format: str | None = None,
) -> Path:
    """Save waveform to disk in WAV, FLAC, OGG, or MP3 format."""
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(wav, dtype=np.float32)

    fmt = (output_format or path.suffix.lstrip(".") or "wav").lower()
    if fmt in {"wav", "flac", "ogg"}:
        sf.write(str(path), audio, sample_rate, format=fmt.upper())
        return path

    # Use pydub (backed by FFmpeg) for MP3 / M4A / other compressed formats.
    try:
        from pydub import AudioSegment
    except ImportError as exc:
        raise RuntimeError(
            f"Exporting to {fmt!r} requires 'pydub' and FFmpeg. "
            "Install FFmpeg or save as .wav/.flac/.ogg."
        ) from exc

    if not ffmpeg_available():
        raise RuntimeError(
            f"Exporting to {fmt!r} requires FFmpeg on PATH. "
            "Install FFmpeg (e.g. `sudo apt-get install ffmpeg` or `brew install ffmpeg`) "
            "or choose .wav output."
        )

    with tempfile.TemporaryDirectory(prefix="khmer_voice_export_") as tmpdir:
        tmp_wav = Path(tmpdir) / "temp.wav"
        sf.write(str(tmp_wav), audio, sample_rate, subtype="PCM_16")
        segment = AudioSegment.from_wav(str(tmp_wav))
        segment.export(str(path), format=fmt)
    return path
