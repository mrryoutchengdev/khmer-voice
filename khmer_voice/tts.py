"""High-level Khmer Text-to-Speech and Voice Cloning API."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from khmer_voice.audio import apply_audio_effects, save_audio
from khmer_voice.backends import TTSBackend, create_backend
from khmer_voice.config import (
    DEFAULT_BACKEND,
    DEFAULT_VOICE,
    DEFAULT_VOXCPM_MODEL_ID,
    SynthesisOptions,
    TTSConfig,
    resolve_default_voices_dir,
)
from khmer_voice.voices import VoiceManager, VoiceProfile

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_khmer_text(text: str) -> str:
    """Normalize Unicode (NFC) and collapse extraneous whitespace while preserving Khmer script."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    # Preserve Khmer combining marks & consonants; collapse repeated spaces/newlines.
    normalized = unicodedata.normalize("NFC", text)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


class KhmerTTS:
    """Simple, production-ready Khmer TTS and Voice Cloning interface.

    Example::

        from khmer_voice import KhmerTTS

        tts = KhmerTTS()
        tts.speak("សួស្តី", voice="male_deep", output="out.wav")
    """

    def __init__(
        self,
        model_id: str = DEFAULT_VOXCPM_MODEL_ID,
        *,
        backend: str = DEFAULT_BACKEND,
        voices_dir: Path | str | None = None,
        device: str | None = None,
        load_denoiser: bool = False,
        optimize: bool = False,
        f5_ckpt_path: str | None = None,
        f5_vocab_path: str | None = None,
        auto_voice_design_fallback: bool = True,
        backend_instance: TTSBackend | None = None,
        config: TTSConfig | None = None,
    ) -> None:
        if config is not None:
            self.config = config
        else:
            self.config = TTSConfig(
                backend=backend,
                model_id=model_id,
                voices_dir=voices_dir if voices_dir is not None else resolve_default_voices_dir(),
                device=device,
                load_denoiser=load_denoiser,
                optimize=optimize,
                f5_ckpt_path=f5_ckpt_path,
                f5_vocab_path=f5_vocab_path,
                auto_voice_design_fallback=auto_voice_design_fallback,
            )

        self.voices = VoiceManager(self.config.voices_dir)
        self._backend: TTSBackend = backend_instance or create_backend(self.config)

    @property
    def backend(self) -> TTSBackend:
        """Return the active synthesis backend instance."""
        return self._backend

    @property
    def sample_rate(self) -> int:
        """Return the backend's native sample rate in Hz."""
        return self._backend.sample_rate

    def load(self) -> KhmerTTS:
        """Eagerly load underlying model weights into memory."""
        self._backend.load()
        return self

    def list_voices(self) -> list[str]:
        """Return all available character voice preset IDs."""
        return self.voices.list_names()

    def get_voice(self, name: str) -> VoiceProfile:
        """Return metadata and paths for a single voice preset."""
        return self.voices.get_profile(name)

    def add_voice(
        self,
        name: str,
        audio_path: Path | str | None = None,
        transcript: str = "",
        **kwargs: Any,
    ) -> VoiceProfile:
        """Register a new custom voice preset in ``voices_dir``."""
        return self.voices.add_profile(name, audio_path=audio_path, transcript=transcript, **kwargs)

    def remove_voice(self, name: str, *, delete_files: bool = True) -> bool:
        """Remove a voice preset from ``voices_dir``."""
        return self.voices.remove_profile(name, delete_files=delete_files)

    def _resolve_profile(
        self,
        voice: str | VoiceProfile | None,
        ref_audio: Path | str | None,
        ref_text: str | None,
    ) -> VoiceProfile | None:
        if ref_audio is not None:
            audio_path = Path(ref_audio).expanduser().resolve()
            if not audio_path.is_file():
                raise FileNotFoundError(f"Reference audio file not found: {audio_path}")
            return VoiceProfile(
                name="custom_ref",
                display_name="Custom Reference",
                audio_path=audio_path,
                transcript=(ref_text or "").strip(),
            )

        if isinstance(voice, VoiceProfile):
            if ref_text is not None:
                return VoiceProfile(
                    name=voice.name,
                    display_name=voice.display_name,
                    description=voice.description,
                    language=voice.language,
                    gender=voice.gender,
                    audio_path=voice.audio_path,
                    transcript=ref_text.strip(),
                    default_pitch_semitones=voice.default_pitch_semitones,
                    default_speed=voice.default_speed,
                    default_style=voice.default_style,
                    notes=voice.notes,
                )
            return voice

        if voice is None:
            return None

        profile = self.voices.get_profile(voice)
        if ref_text is not None:
            profile = VoiceProfile(
                name=profile.name,
                display_name=profile.display_name,
                description=profile.description,
                language=profile.language,
                gender=profile.gender,
                audio_path=profile.audio_path,
                transcript=ref_text.strip(),
                default_pitch_semitones=profile.default_pitch_semitones,
                default_speed=profile.default_speed,
                default_style=profile.default_style,
                notes=profile.notes,
            )
        return profile

    def synthesize(
        self,
        text: str,
        *,
        voice: str | VoiceProfile | None = DEFAULT_VOICE,
        ref_audio: Path | str | None = None,
        ref_text: str | None = None,
        pitch_semitones: float | None = None,
        speed: float | None = None,
        style: str | None = None,
        loudness_norm: bool = False,
        cfg_value: float = 2.0,
        inference_timesteps: int = 10,
        normalize: bool = False,
        denoise: bool = False,
        retry_badcase: bool = True,
        retry_badcase_max_times: int = 3,
        retry_badcase_ratio_threshold: float = 6.0,
        seed: int | None = None,
        nfe_step: int = 32,
        options: SynthesisOptions | None = None,
    ) -> tuple[np.ndarray, int]:
        """Synthesize Khmer speech and return ``(waveform_float32, sample_rate)``."""
        clean_text = normalize_khmer_text(text)
        if not clean_text:
            raise ValueError("Input text must not be empty.")

        profile = self._resolve_profile(voice=voice, ref_audio=ref_audio, ref_text=ref_text)

        opts = options or SynthesisOptions(
            cfg_value=cfg_value,
            inference_timesteps=inference_timesteps,
            normalize=normalize,
            denoise=denoise,
            retry_badcase=retry_badcase,
            retry_badcase_max_times=retry_badcase_max_times,
            retry_badcase_ratio_threshold=retry_badcase_ratio_threshold,
            seed=seed,
            pitch_semitones=pitch_semitones,
            speed=speed,
            loudness_norm=loudness_norm,
            style=style,
            nfe_step=nfe_step,
        )

        wav, sr = self._backend.synthesize(clean_text, profile, opts)

        # Apply explicit pitch/speed or preset defaults
        eff_pitch = (
            opts.pitch_semitones
            if opts.pitch_semitones is not None
            else (profile.default_pitch_semitones if profile else 0.0)
        )
        eff_speed = (
            opts.speed
            if opts.speed is not None
            else (profile.default_speed if profile else 1.0)
        )

        # Note: F5-TTS already handles speed during inference; only apply post-FX speed when using other backends.
        post_speed = 1.0 if self._backend.name == "f5tts" else float(eff_speed)
        wav, sr = apply_audio_effects(
            wav,
            sr,
            pitch_semitones=float(eff_pitch),
            speed=post_speed,
            loudness_norm=bool(opts.loudness_norm),
        )
        return wav, sr

    def speak(
        self,
        text: str,
        voice: str | VoiceProfile | None = DEFAULT_VOICE,
        output: Path | str = "out.wav",
        *,
        ref_audio: Path | str | None = None,
        ref_text: str | None = None,
        pitch_semitones: float | None = None,
        speed: float | None = None,
        style: str | None = None,
        loudness_norm: bool = False,
        output_format: str | None = None,
        cfg_value: float = 2.0,
        inference_timesteps: int = 10,
        normalize: bool = False,
        denoise: bool = False,
        seed: int | None = None,
        nfe_step: int = 32,
        **extra_options: Any,
    ) -> Path:
        """Synthesize *text* and save the resulting audio file to *output*.

        Returns:
            Resolved :class:`pathlib.Path` to the written audio file.
        """
        wav, sr = self.synthesize(
            text,
            voice=voice,
            ref_audio=ref_audio,
            ref_text=ref_text,
            pitch_semitones=pitch_semitones,
            speed=speed,
            style=style,
            loudness_norm=loudness_norm,
            cfg_value=cfg_value,
            inference_timesteps=inference_timesteps,
            normalize=normalize,
            denoise=denoise,
            seed=seed,
            nfe_step=nfe_step,
            **extra_options,
        )
        return save_audio(wav, sr, output, output_format=output_format)

    def batch_speak(
        self,
        items: Sequence[str],
        *,
        voice: str | VoiceProfile | None = DEFAULT_VOICE,
        output_dir: Path | str = "outputs",
        prefix: str = "khmer",
        output_format: str = "wav",
        **kwargs: Any,
    ) -> list[Path]:
        """Synthesize multiple utterances into numbered files inside *output_dir*."""
        out_dir = Path(output_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        ext = output_format.lstrip(".").lower()
        written: list[Path] = []
        for idx, text in enumerate(items, start=1):
            out_path = out_dir / f"{prefix}_{idx:03d}.{ext}"
            written.append(
                self.speak(text, voice=voice, output=out_path, output_format=ext, **kwargs)
            )
        return written

    def stream(
        self,
        text: str,
        *,
        voice: str | VoiceProfile | None = DEFAULT_VOICE,
        ref_audio: Path | str | None = None,
        ref_text: str | None = None,
        style: str | None = None,
        cfg_value: float = 2.0,
        inference_timesteps: int = 10,
        normalize: bool = False,
        denoise: bool = False,
        seed: int | None = None,
    ) -> Iterator[tuple[np.ndarray, int]]:
        """Yield ``(waveform_chunk_float32, sample_rate)`` chunks for low-latency playback."""
        clean_text = normalize_khmer_text(text)
        if not clean_text:
            raise ValueError("Input text must not be empty.")
        profile = self._resolve_profile(voice=voice, ref_audio=ref_audio, ref_text=ref_text)
        opts = SynthesisOptions(
            cfg_value=cfg_value,
            inference_timesteps=inference_timesteps,
            normalize=normalize,
            denoise=denoise,
            seed=seed,
            style=style,
        )
        yield from self._backend.stream(clean_text, profile, opts)

    def __repr__(self) -> str:
        return (
            f"KhmerTTS(backend={self._backend.name!r}, model_id={self.config.model_id!r}, "
            f"voices_dir={str(self.config.voices_dir)!r})"
        )
