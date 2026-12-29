"""Unit tests for audio post-processing and export helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from khmer_voice.audio import apply_audio_effects, build_ffmpeg_filter, save_audio


def _sine_wave(sr: int = 16000, duration: float = 0.5, freq: float = 440.0) -> np.ndarray:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    return (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_build_ffmpeg_filter_pitch_and_speed() -> None:
    flt = build_ffmpeg_filter(48000, pitch_semitones=-3.0, speed=1.1, loudness_norm=True)
    assert "asetrate=" in flt
    assert "aresample=48000" in flt
    assert "atempo=" in flt
    assert "loudnorm=" in flt


def test_build_ffmpeg_filter_extreme_tempo_chained() -> None:
    flt = build_ffmpeg_filter(16000, pitch_semitones=0.0, speed=3.0)
    assert flt.count("atempo=") >= 2


def test_apply_audio_effects_noop() -> None:
    wav = _sine_wave()
    out, sr = apply_audio_effects(wav, 16000, pitch_semitones=0.0, speed=1.0, loudness_norm=False)
    assert sr == 16000
    assert np.allclose(out, wav)


def test_apply_audio_effects_validates_bounds() -> None:
    wav = _sine_wave()
    with pytest.raises(ValueError):
        apply_audio_effects(wav, 16000, pitch_semitones=20.0)
    with pytest.raises(ValueError):
        apply_audio_effects(wav, 16000, speed=0.1)


def test_apply_audio_effects_modifies_audio() -> None:
    wav = _sine_wave()
    out, sr = apply_audio_effects(wav, 16000, pitch_semitones=-2.0, speed=1.25, loudness_norm=True)
    assert sr == 16000
    assert out.size > 0
    assert out.dtype == np.float32
    assert np.max(np.abs(out)) <= 1.0


def test_save_audio_wav_and_flac(tmp_path: Path) -> None:
    wav = _sine_wave()
    wav_path = save_audio(wav, 16000, tmp_path / "out.wav")
    assert wav_path.is_file()
    data, sr = sf.read(str(wav_path))
    assert sr == 16000
    assert len(data) == len(wav)

    flac_path = save_audio(wav, 16000, tmp_path / "out.flac")
    assert flac_path.is_file()
