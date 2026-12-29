"""Unit tests for KhmerTTS high-level API and VoxCPM2Backend dispatch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from khmer_voice import KhmerTTS, VoiceProfile, normalize_khmer_text
from khmer_voice.backends.voxcpm_backend import VoxCPM2Backend, _format_styled_text
from khmer_voice.config import SynthesisOptions, TTSConfig


def _write_tone(path: Path, sr: int = 16000, duration: float = 0.5) -> Path:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    sf.write(str(path), (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32), sr)
    return path


def test_normalize_khmer_text() -> None:
    assert normalize_khmer_text("  សួស្តី\n   កម្ពុជា  ") == "សួស្តី កម្ពុជា"
    assert normalize_khmer_text("") == ""


def test_format_styled_text() -> None:
    assert _format_styled_text("សួស្តី", "deep, calm") == "(deep, calm)សួស្តី"
    assert _format_styled_text("(already)សួស្តី", "deep") == "(already)សួស្តី"
    assert _format_styled_text("សួស្តី", None) == "សួស្តី"


def test_khmer_tts_speak_mock_backend(tmp_path: Path) -> None:
    tts = KhmerTTS(backend="mock")
    out = tmp_path / "hello.wav"
    saved = tts.speak("សួស្តី", voice="male_deep", output=out)
    assert saved == out.resolve()
    assert saved.is_file()
    data, sr = sf.read(str(saved))
    assert sr == 16000
    assert data.size > 0


def test_khmer_tts_batch_and_stream(tmp_path: Path) -> None:
    tts = KhmerTTS(backend="mock")
    paths = tts.batch_speak(["សួស្តី", "អរគុណ"], voice="female_light", output_dir=tmp_path)
    assert len(paths) == 2
    assert all(p.is_file() for p in paths)

    chunks = list(tts.stream("សួស្តី", voice="female_light"))
    assert len(chunks) == 1
    assert chunks[0][1] == 16000


def test_khmer_tts_empty_text_raises() -> None:
    tts = KhmerTTS(backend="mock")
    with pytest.raises(ValueError):
        tts.synthesize("   ")


def test_voxcpm2_kwargs_ultimate_controllable_and_voice_design(tmp_path: Path) -> None:
    cfg = TTSConfig(backend="voxcpm2", voices_dir=tmp_path)
    backend = VoxCPM2Backend(cfg)
    opts = SynthesisOptions(cfg_value=2.5, inference_timesteps=12, seed=7)

    real_wav = _write_tone(tmp_path / "speaker.wav")

    # Ultimate cloning (real audio + transcript)
    p_ult = VoiceProfile(name="u", audio_path=real_wav, transcript="សួស្តី")
    kw_ult: dict[str, Any] = backend._build_generate_kwargs("អរគុណ", p_ult, opts)
    assert kw_ult["reference_wav_path"] == str(real_wav)
    assert kw_ult["prompt_wav_path"] == str(real_wav)
    assert kw_ult["prompt_text"] == "សួស្តី"
    assert kw_ult["text"] == "អរគុណ"
    assert kw_ult["seed"] == 7

    # Controllable cloning (real audio, no transcript)
    p_ctrl = VoiceProfile(name="c", audio_path=real_wav, transcript="", default_style="cheerful")
    kw_ctrl = backend._build_generate_kwargs("អរគុណ", p_ctrl, opts)
    assert kw_ctrl["reference_wav_path"] == str(real_wav)
    assert "prompt_wav_path" not in kw_ctrl
    assert kw_ctrl["text"] == "(cheerful)អរគុណ"

    # Explicit style cue switches to controllable_clone so the cue takes effect
    opts_styled = SynthesisOptions(cfg_value=2.5, inference_timesteps=12, seed=7, style="calm, slow")
    kw_styled = backend._build_generate_kwargs("អរគុណ", p_ult, opts_styled)
    assert kw_styled["reference_wav_path"] == str(real_wav)
    assert "prompt_wav_path" not in kw_styled
    assert kw_styled["text"] == "(calm, slow)អរគុណ"

    # Voice Design fallback (no real audio, description present)
    p_vd = VoiceProfile(name="v", audio_path=None, description="deep male voice")
    kw_vd = backend._build_generate_kwargs("អរគុណ", p_vd, opts)
    assert "reference_wav_path" not in kw_vd
    assert "prompt_wav_path" not in kw_vd
    assert kw_vd["text"] == "(deep male voice)អរគុណ"


def test_torch_jit_script_compat_shim(monkeypatch) -> None:
    import sys
    import types

    from khmer_voice.backends.voxcpm_backend import _ensure_torch_jit_script_compat

    fake_torch = types.SimpleNamespace(__version__="2.16.0", jit=types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert not hasattr(fake_torch.jit, "script")

    _ensure_torch_jit_script_compat()
    assert hasattr(fake_torch.jit, "script")

    def sample(x: int) -> int:
        return x + 1

    # Supports both direct call and decorator syntax
    assert fake_torch.jit.script(sample)(2) == 3
    assert fake_torch.jit.script()(sample)(3) == 4


def test_voxcpm2_passes_optimize_flag(monkeypatch, tmp_path: Path) -> None:
    import sys
    import types

    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeVoxCPM:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> Any:
            calls.append((model_id, kwargs))
            return types.SimpleNamespace(tts_model=types.SimpleNamespace(sample_rate=48000))

    monkeypatch.setitem(sys.modules, "voxcpm", types.SimpleNamespace(VoxCPM=FakeVoxCPM))

    b_default = VoxCPM2Backend(TTSConfig(backend="voxcpm2", voices_dir=tmp_path))
    b_default.load()
    assert calls[-1][1]["optimize"] is False
    assert calls[-1][1]["load_denoiser"] is False
    assert b_default.sample_rate == 48000

    b_opt = VoxCPM2Backend(TTSConfig(backend="voxcpm2", voices_dir=tmp_path, optimize=True))
    b_opt.load()
    assert calls[-1][1]["optimize"] is True
