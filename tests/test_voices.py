"""Unit tests for voice profile management."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from khmer_voice.voices import VoiceManager, is_silent_or_placeholder_wav, sanitize_voice_name


def _write_tone(path: Path, freq: float = 220.0, duration: float = 0.5, sr: int = 16000) -> Path:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    wav = (0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), wav, sr)
    return path


def _write_silence(path: Path, duration: float = 0.5, sr: int = 16000) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * int(sr * duration))
    return path


def test_sanitize_voice_name_valid() -> None:
    assert sanitize_voice_name("male_deep") == "male_deep"
    assert sanitize_voice_name("  narrator-01 ") == "narrator-01"


@pytest.mark.parametrize("bad_name", ["", "../evil", "bad name", "a/b", ".hidden"])
def test_sanitize_voice_name_invalid(bad_name: str) -> None:
    with pytest.raises(ValueError):
        sanitize_voice_name(bad_name)


def test_detect_silent_and_real_audio(tmp_path: Path) -> None:
    silent = _write_silence(tmp_path / "silent.wav")
    real = _write_tone(tmp_path / "real.wav")
    assert is_silent_or_placeholder_wav(silent) is True
    assert is_silent_or_placeholder_wav(None) is True
    assert is_silent_or_placeholder_wav(real) is False


def test_repo_default_presets_exist() -> None:
    repo_voices = Path(__file__).resolve().parent.parent / "voices"
    manager = VoiceManager(repo_voices)
    names = manager.list_names()
    assert "male_deep" in names
    assert "female_light" in names

    male = manager.get_profile("male_deep")
    female = manager.get_profile("female_light")
    assert male.transcript
    assert female.transcript
    assert male.audio_path is not None and male.audio_path.is_file()
    assert female.audio_path is not None and female.audio_path.is_file()
    # Included WAVs are silent placeholders -> graceful Voice Design fallback
    assert male.cloning_mode == "voice_design"
    assert female.cloning_mode == "voice_design"


def test_add_get_and_remove_voice(tmp_path: Path) -> None:
    voices_dir = tmp_path / "voices"
    manager = VoiceManager(voices_dir)
    sample = _write_tone(tmp_path / "sample.wav")

    profile = manager.add_profile(
        "hero_male",
        audio_path=sample,
        transcript="សួស្តីកម្ពុជា",
        display_name="Hero Male",
        gender="male",
        default_pitch_semitones=-2.0,
        default_speed=0.95,
    )
    assert profile.name == "hero_male"
    assert profile.has_reference_audio is True
    assert profile.cloning_mode == "ultimate_clone"
    assert profile.transcript == "សួស្តីកម្ពុជា"
    assert manager.get_profile("hero_male").default_pitch_semitones == -2.0

    assert manager.remove_profile("hero_male") is True
    assert manager.remove_profile("hero_male") is False
    with pytest.raises(KeyError):
        manager.get_profile("hero_male")
