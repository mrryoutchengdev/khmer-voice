"""Deterministic synthetic backend for offline testing and CI smoke checks.

Never selected automatically; opt in explicitly via ``KhmerTTS(backend="mock")``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from khmer_voice.backends.base import TTSBackend
from khmer_voice.config import SynthesisOptions, TTSConfig

if TYPE_CHECKING:
    from khmer_voice.voices import VoiceProfile

MOCK_SAMPLE_RATE = 16_000


class MockBackend(TTSBackend):
    """Generates a short tone whose frequency reflects the voice preset (for tests only)."""

    name = "mock"

    def __init__(self, config: TTSConfig | None = None) -> None:
        self.config = config
        self._loaded = False

    @property
    def sample_rate(self) -> int:
        return MOCK_SAMPLE_RATE

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def synthesize(
        self,
        text: str,
        profile: VoiceProfile | None,
        options: SynthesisOptions,
    ) -> tuple[np.ndarray, int]:
        self.load()
        duration = max(0.3, min(3.0, 0.08 * max(1, len(text))))
        n_samples = int(MOCK_SAMPLE_RATE * duration)
        t = np.linspace(0.0, duration, num=n_samples, endpoint=False)

        # Distinguish presets audibly for smoke tests
        base_freq = 160.0
        if profile is not None:
            if profile.gender == "female" or "light" in profile.name:
                base_freq = 320.0
            elif profile.gender == "male" or "deep" in profile.name:
                base_freq = 120.0

        envelope = np.hanning(n_samples).astype(np.float32)
        wav = (0.25 * np.sin(2.0 * np.pi * base_freq * t) * envelope).astype(np.float32)
        return wav, MOCK_SAMPLE_RATE
