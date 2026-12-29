"""Backend registry and factory helpers."""

from __future__ import annotations

from khmer_voice.backends.base import TTSBackend
from khmer_voice.backends.f5tts_backend import F5TTSBackend
from khmer_voice.backends.mock_backend import MockBackend
from khmer_voice.backends.voxcpm_backend import VoxCPM2Backend
from khmer_voice.config import TTSConfig

BACKEND_REGISTRY: dict[str, type[TTSBackend]] = {
    "voxcpm2": VoxCPM2Backend,
    "voxcpm": VoxCPM2Backend,
    "f5tts": F5TTSBackend,
    "f5-tts": F5TTSBackend,
    "mock": MockBackend,
}


def create_backend(config: TTSConfig) -> TTSBackend:
    """Instantiate a backend from ``config.backend``."""
    key = config.backend.lower().strip()
    cls = BACKEND_REGISTRY.get(key)
    if cls is None:
        supported = ", ".join(sorted(BACKEND_REGISTRY.keys()))
        raise ValueError(f"Unknown backend {config.backend!r}. Supported: {supported}")
    return cls(config)


__all__ = [
    "BACKEND_REGISTRY",
    "F5TTSBackend",
    "MockBackend",
    "TTSBackend",
    "VoxCPM2Backend",
    "create_backend",
]
