"""Configuration dataclasses and defaults for khmer-voice."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_BACKEND = os.getenv("KHMER_VOICE_BACKEND", "voxcpm2")
DEFAULT_VOXCPM_MODEL_ID = os.getenv("KHMER_VOICE_MODEL", "openbmb/VoxCPM2")
DEFAULT_SAMPLE_RATE = 48_000
DEFAULT_VOICE = "male_deep"


def resolve_default_voices_dir() -> Path:
    """Resolve the active voices directory in priority order.

    1. ``KHMER_VOICE_DIR`` environment variable (if set).
    2. ``./voices`` relative to the current working directory (if it exists).
    3. Repository-root ``voices/`` relative to this package (editable / clone install).
    4. Packaged fallback ``khmer_voice/_default_voices/`` (wheel / git+ pip install).
    """
    env_dir = os.getenv("KHMER_VOICE_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    cwd_voices = Path.cwd() / "voices"
    if cwd_voices.is_dir():
        return cwd_voices.resolve()

    repo_voices = Path(__file__).resolve().parent.parent / "voices"
    if repo_voices.is_dir():
        return repo_voices

    return Path(__file__).resolve().parent / "_default_voices"


@dataclass
class TTSConfig:
    """Engine-level configuration for :class:`khmer_voice.KhmerTTS`."""

    backend: str = DEFAULT_BACKEND
    model_id: str = DEFAULT_VOXCPM_MODEL_ID
    voices_dir: Path | str = field(default_factory=resolve_default_voices_dir)
    device: str | None = None
    load_denoiser: bool = False
    optimize: bool = False
    # Optional F5-TTS Khmer checkpoint settings
    f5_ckpt_path: str | None = None
    f5_vocab_path: str | None = None
    f5_vocoder_name: str = "vocos"
    # Behavior flags
    auto_voice_design_fallback: bool = True

    def __post_init__(self) -> None:
        self.voices_dir = Path(self.voices_dir).expanduser().resolve()
        self.backend = self.backend.lower().strip()


@dataclass
class SynthesisOptions:
    """Per-request synthesis parameters."""

    cfg_value: float = 2.0
    inference_timesteps: int = 10
    normalize: bool = False
    denoise: bool = False
    retry_badcase: bool = True
    retry_badcase_max_times: int = 3
    retry_badcase_ratio_threshold: float = 6.0
    seed: int | None = None
    # Post-processing tone tuning
    pitch_semitones: float | None = None
    speed: float | None = None
    loudness_norm: bool = False
    # Optional VoxCPM2 style instruction (e.g. "slow, dramatic, whispered")
    style: str | None = None
    # Output format (inferred from output filename if omitted)
    output_format: str | None = None
    # F5-TTS optional controls
    nfe_step: int = 32
    sway_sampling_coef: float = -1.0
