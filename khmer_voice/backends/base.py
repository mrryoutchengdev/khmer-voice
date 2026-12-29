"""Pluggable TTS backend abstractions for khmer-voice."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from khmer_voice.config import SynthesisOptions
    from khmer_voice.voices import VoiceProfile


class TTSBackend(ABC):
    """Abstract base class implemented by all synthesis backends."""

    name: str = "base"

    @property
    @abstractmethod
    def sample_rate(self) -> int:
        """Native output sample rate in Hz."""

    @property
    def is_loaded(self) -> bool:
        """Whether the underlying model weights are currently loaded."""
        return False

    @abstractmethod
    def load(self) -> None:
        """Load underlying model weights into memory."""

    @abstractmethod
    def synthesize(
        self,
        text: str,
        profile: VoiceProfile | None,
        options: SynthesisOptions,
    ) -> tuple[np.ndarray, int]:
        """Synthesize *text* using *profile* and return ``(waveform_float32, sample_rate)``."""

    def stream(
        self,
        text: str,
        profile: VoiceProfile | None,
        options: SynthesisOptions,
    ) -> Iterator[tuple[np.ndarray, int]]:
        """Yield ``(chunk_float32, sample_rate)``. Falls back to single-chunk synthesis."""
        yield self.synthesize(text, profile, options)
