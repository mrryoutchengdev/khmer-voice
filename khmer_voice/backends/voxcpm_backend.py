"""VoxCPM2 backend for multilingual Khmer TTS, Voice Design, and Voice Cloning.

Supports:
- Ultimate Cloning: reference_wav_path + prompt_wav_path + prompt_text
- Controllable Voice Cloning: reference_wav_path + optional (style) tag
- Voice Design: (description)text with no reference audio (used automatically
  when a preset WAV is a silent placeholder and auto_voice_design_fallback is enabled)
- Streaming synthesis via VoxCPM2.generate_streaming()
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from khmer_voice.backends.base import TTSBackend
from khmer_voice.config import DEFAULT_SAMPLE_RATE, SynthesisOptions, TTSConfig

if TYPE_CHECKING:
    from khmer_voice.voices import VoiceProfile

logger = logging.getLogger(__name__)


def _format_styled_text(text: str, instruction: str | None) -> str:
    """Prepend a VoxCPM2 parenthesized voice/style instruction when provided."""
    if not instruction:
        return text
    clean = instruction.strip().strip("()")
    if not clean:
        return text
    # Avoid double-prefixing if caller already supplied "(...)"
    if text.lstrip().startswith("(") and ")" in text:
        return text
    return f"({clean}){text}"


def _ensure_torch_jit_script_compat() -> None:
    """Restore a no-op ``torch.jit.script`` on PyTorch 2.16+ where TorchScript APIs were removed.

    VoxCPM2's ``audio_vae.py`` decorates helper functions with ``@torch.jit.script`` at import time.
    Installing ``torch<2.16`` is preferred, while this shim prevents hard import crashes on 2.16+.
    """
    try:
        import torch
    except ImportError:
        return

    jit_mod = getattr(torch, "jit", None)
    if jit_mod is None or hasattr(jit_mod, "script"):
        return

    def _noop_script(obj: Any = None, *_args: Any, **_kwargs: Any) -> Any:
        if obj is None:
            return lambda fn: fn
        return obj

    logger.warning(
        "PyTorch %s removed torch.jit.script; installing a no-op decorator so VoxCPM2 can load. "
        "For full compatibility, install torch<2.16.",
        getattr(torch, "__version__", "unknown"),
    )
    jit_mod.script = _noop_script


class VoxCPM2Backend(TTSBackend):
    """Inference wrapper around ``openbmb/VoxCPM2`` (via the ``voxcpm`` package)."""

    name = "voxcpm2"

    def __init__(self, config: TTSConfig) -> None:
        self.config = config
        self._model: Any = None
        self._sample_rate: int = DEFAULT_SAMPLE_RATE

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return

        _ensure_torch_jit_script_compat()

        try:
            from voxcpm import VoxCPM
        except ImportError as exc:
            raise ImportError(
                "The 'voxcpm' package is required for the default VoxCPM2 backend.\n"
                "Install it with:\n"
                "  pip install voxcpm\n"
                "or install all khmer-voice extras:\n"
                '  pip install -e ".[all]"\n'
                "Note: VoxCPM2 requires Python 3.10-3.12 and PyTorch >= 2.5.0, < 2.16."
            ) from exc

        logger.info(
            "Loading VoxCPM2 model %r (load_denoiser=%s, optimize=%s)...",
            self.config.model_id,
            self.config.load_denoiser,
            self.config.optimize,
        )
        load_kwargs: dict[str, Any] = {
            "load_denoiser": self.config.load_denoiser,
            "optimize": bool(self.config.optimize),
        }
        if self.config.device:
            load_kwargs["device"] = self.config.device

        try:
            self._model = VoxCPM.from_pretrained(self.config.model_id, **load_kwargs)
        except TypeError as exc:
            # Older/newer voxcpm versions may not accept optimize/device in from_pretrained
            msg = str(exc)
            trimmed = dict(load_kwargs)
            for optional_key in ("device", "optimize"):
                if optional_key in msg and optional_key in trimmed:
                    trimmed.pop(optional_key)
            if trimmed == load_kwargs:
                trimmed = {"load_denoiser": self.config.load_denoiser}
            self._model = VoxCPM.from_pretrained(self.config.model_id, **trimmed)

        tts_model = getattr(self._model, "tts_model", None)
        sr = getattr(tts_model, "sample_rate", None)
        if isinstance(sr, (int, float)) and sr > 0:
            self._sample_rate = int(sr)
        logger.info("VoxCPM2 loaded (native sample rate: %d Hz).", self._sample_rate)

    def _build_generate_kwargs(
        self,
        text: str,
        profile: VoiceProfile | None,
        options: SynthesisOptions,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "cfg_value": float(options.cfg_value),
            "inference_timesteps": int(options.inference_timesteps),
            "normalize": bool(options.normalize),
            "denoise": bool(options.denoise),
            "retry_badcase": bool(options.retry_badcase),
            "retry_badcase_max_times": int(options.retry_badcase_max_times),
            "retry_badcase_ratio_threshold": float(options.retry_badcase_ratio_threshold),
        }
        if options.seed is not None:
            kwargs["seed"] = int(options.seed)

        style_instruction = options.style or (profile.default_style if profile else "")

        if profile is not None and profile.has_reference_audio:
            ref_path = str(profile.audio_path)
            if profile.transcript.strip() and not options.style:
                # Ultimate Cloning: exact transcript + reference audio continuation
                logger.debug("VoxCPM2 mode: ultimate_clone (%s)", profile.name)
                kwargs["reference_wav_path"] = ref_path
                kwargs["prompt_wav_path"] = ref_path
                kwargs["prompt_text"] = profile.transcript.strip()
                kwargs["text"] = text
            else:
                # Controllable Voice Cloning: reference timbre + optional style cue
                logger.debug("VoxCPM2 mode: controllable_clone (%s)", profile.name)
                kwargs["reference_wav_path"] = ref_path
                kwargs["text"] = _format_styled_text(text, style_instruction)
        elif profile is not None and self.config.auto_voice_design_fallback and profile.description:
            # Voice Design fallback when preset WAV is a silent placeholder or omitted
            logger.info(
                "Preset %r has no active reference audio; using VoxCPM2 Voice Design mode.",
                profile.name,
            )
            combined_desc = profile.description
            if style_instruction and style_instruction.lower() not in combined_desc.lower():
                combined_desc = f"{combined_desc}, {style_instruction}"
            kwargs["text"] = _format_styled_text(text, combined_desc)
        else:
            kwargs["text"] = _format_styled_text(text, style_instruction)

        return kwargs

    def synthesize(
        self,
        text: str,
        profile: VoiceProfile | None,
        options: SynthesisOptions,
    ) -> tuple[np.ndarray, int]:
        self.load()
        kwargs = self._build_generate_kwargs(text, profile, options)
        wav = self._call_generate(self._model.generate, kwargs)
        return np.asarray(wav, dtype=np.float32), self._sample_rate

    def stream(
        self,
        text: str,
        profile: VoiceProfile | None,
        options: SynthesisOptions,
    ) -> Iterator[tuple[np.ndarray, int]]:
        self.load()
        if not hasattr(self._model, "generate_streaming"):
            yield self.synthesize(text, profile, options)
            return

        kwargs = self._build_generate_kwargs(text, profile, options)
        for chunk in self._model.generate_streaming(**kwargs):
            yield np.asarray(chunk, dtype=np.float32), self._sample_rate

    @staticmethod
    def _call_generate(fn: Any, kwargs: dict[str, Any]) -> Any:
        try:
            return fn(**kwargs)
        except TypeError as exc:
            # Graceful fallback for older VoxCPM 1.x API without seed/reference_wav_path
            msg = str(exc)
            trimmed = dict(kwargs)
            changed = False
            for optional_key in ("seed", "reference_wav_path"):
                if optional_key in msg and optional_key in trimmed:
                    trimmed.pop(optional_key)
                    changed = True
            if changed:
                return fn(**trimmed)
            raise
