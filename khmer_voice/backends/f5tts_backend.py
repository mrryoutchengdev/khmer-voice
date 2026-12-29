"""Optional F5-TTS backend for fine-tuned Khmer checkpoints (e.g. REaksaa/F5-TTS-Khmer)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from khmer_voice.backends.base import TTSBackend
from khmer_voice.config import SynthesisOptions, TTSConfig

if TYPE_CHECKING:
    from khmer_voice.voices import VoiceProfile

logger = logging.getLogger(__name__)

F5_DEFAULT_SAMPLE_RATE = 24_000


class F5TTSBackend(TTSBackend):
    """Adapter for F5-TTS DiT Flow-Matching Khmer checkpoints."""

    name = "f5tts"

    def __init__(self, config: TTSConfig) -> None:
        self.config = config
        self._model: Any = None
        self._vocoder: Any = None
        self._device: str = "cpu"
        self._sample_rate: int = F5_DEFAULT_SAMPLE_RATE

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._vocoder is not None

    def load(self) -> None:
        if self.is_loaded:
            return

        if not self.config.f5_ckpt_path:
            raise ValueError(
                "F5-TTS backend requires `f5_ckpt_path` pointing to a fine-tuned Khmer checkpoint "
                "(e.g. downloaded from Hugging Face repo 'REaksaa/F5-TTS-Khmer')."
            )

        try:
            import torch
            from f5_tts.infer.utils_infer import load_model, load_vocoder
            from f5_tts.model import DiT
        except ImportError as exc:
            raise ImportError(
                "The 'f5-tts' package is required for backend='f5tts'.\n"
                'Install it with: pip install -e ".[f5tts]"'
            ) from exc

        if self.config.device:
            self._device = self.config.device
        elif torch.cuda.is_available():
            self._device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self._device = "mps"
        else:
            self._device = "cpu"

        logger.info("Loading F5-TTS vocoder (%s) on %s...", self.config.f5_vocoder_name, self._device)
        self._vocoder = load_vocoder(vocoder_name=self.config.f5_vocoder_name, device=self._device)

        model_cfg = {
            "dim": 1024,
            "depth": 22,
            "heads": 16,
            "ff_mult": 2,
            "text_dim": 512,
            "conv_layers": 4,
        }
        logger.info("Loading F5-TTS checkpoint %r...", self.config.f5_ckpt_path)
        self._model = load_model(
            DiT,
            model_cfg,
            self.config.f5_ckpt_path,
            vocab_file=self.config.f5_vocab_path or "",
            device=self._device,
        )

    def synthesize(
        self,
        text: str,
        profile: VoiceProfile | None,
        options: SynthesisOptions,
    ) -> tuple[np.ndarray, int]:
        self.load()
        from f5_tts.infer.utils_infer import infer_process

        if profile is None or not profile.has_reference_audio:
            raise ValueError(
                "F5-TTS requires a non-silent reference audio clip for voice cloning. "
                "Replace the placeholder WAV in voices/ or pass ref_audio=..."
            )

        speed = float(options.speed) if options.speed is not None else float(profile.default_speed)
        wav, sr, _ = infer_process(
            ref_audio=str(profile.audio_path),
            ref_text=profile.transcript.strip(),
            gen_text=text,
            model_obj=self._model,
            vocoder=self._vocoder,
            device=self._device,
            nfe_step=int(options.nfe_step),
            cfg_strength=float(options.cfg_value),
            sway_sampling_coef=float(options.sway_sampling_coef),
            speed=speed,
        )
        self._sample_rate = int(sr)
        return np.asarray(wav, dtype=np.float32), self._sample_rate
