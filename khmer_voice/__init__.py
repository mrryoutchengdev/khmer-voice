"""khmer-voice: Custom Khmer Text-to-Speech (TTS) and Voice Cloning toolkit."""

from khmer_voice.audio import apply_audio_effects, ffmpeg_available, save_audio
from khmer_voice.config import SynthesisOptions, TTSConfig
from khmer_voice.tts import KhmerTTS, normalize_khmer_text
from khmer_voice.voices import VoiceManager, VoiceProfile

__version__ = "0.12.0"

__all__ = [
    "KhmerTTS",
    "SynthesisOptions",
    "TTSConfig",
    "VoiceManager",
    "VoiceProfile",
    "__version__",
    "apply_audio_effects",
    "ffmpeg_available",
    "normalize_khmer_text",
    "save_audio",
]
