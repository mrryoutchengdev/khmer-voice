"""FastAPI REST API server for khmer-voice (used by the Android app, bots, and web clients).

Install API extras with:
    pip install "khmer-voice[api]"   # or "khmer-voice[all]"

Run locally:
    khmer-voice api --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Annotated, Any

from khmer_voice import KhmerTTS, __version__, ffmpeg_available
from khmer_voice.config import DEFAULT_BACKEND, DEFAULT_VOICE, DEFAULT_VOXCPM_MODEL_ID

_MIME_TYPES: dict[str, str] = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
    "ogg": "audio/ogg",
}


def _check_api_key(provided: str | None, expected: str | None, status_exc: Any) -> None:
    if not expected:
        return
    if not provided or provided != expected:
        raise status_exc(status_code=401, detail="Invalid or missing X-API-Key header.")


def create_api_app(
    *,
    backend: str = DEFAULT_BACKEND,
    model_id: str = DEFAULT_VOXCPM_MODEL_ID,
    voices_dir: Path | str | None = None,
    load_denoiser: bool = False,
    api_key: str | None = None,
) -> Any:
    """Create and return the FastAPI application."""
    try:
        from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import Response
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise ImportError(
            "FastAPI extras are required for the REST API server.\n"
            'Install with: pip install "khmer-voice[api]"'
        ) from exc

    expected_key = api_key if api_key is not None else os.getenv("KHMER_VOICE_API_KEY") or None
    tts = KhmerTTS(
        model_id=model_id,
        backend=backend,
        voices_dir=voices_dir,
        load_denoiser=load_denoiser,
    )

    app = FastAPI(
        title="Khmer Voice API",
        version=__version__,
        description="REST API for custom Khmer Text-to-Speech (TTS) and Voice Cloning.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Elapsed-Seconds", "X-Voice-Mode", "X-Backend"],
    )

    class SpeakRequest(BaseModel):
        text: str = Field(..., min_length=1, description="Khmer text to synthesize.")
        voice: str = Field(default=DEFAULT_VOICE, description="Preset voice ID.")
        style: str | None = Field(default=None, description="Optional VoxCPM2 style cue.")
        pitch_semitones: float = Field(default=0.0, ge=-12.0, le=12.0)
        speed: float = Field(default=1.0, ge=0.25, le=4.0)
        loudness_norm: bool = Field(default=False)
        output_format: str = Field(default="wav", pattern="^(wav|mp3|flac|ogg)$")
        inference_timesteps: int = Field(default=6, ge=4, le=32)
        retry_badcase: bool = Field(default=False)
        cfg_value: float = Field(default=2.0, ge=1.0, le=4.0)
        seed: int | None = Field(default=None)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "backend": tts.backend.name,
            "model_id": tts.config.model_id,
            "ffmpeg": ffmpeg_available(),
            "auth_required": bool(expected_key),
            "voices": tts.list_voices(),
        }

    @app.get("/voices")
    def list_voices(
        x_api_key: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        _check_api_key(x_api_key, expected_key, HTTPException)
        profiles = [p.to_dict() for p in tts.voices.list_profiles()]
        return {"voices": profiles}

    @app.post("/speak")
    def speak(
        req: SpeakRequest,
        x_api_key: Annotated[str | None, Header()] = None,
    ) -> Response:
        _check_api_key(x_api_key, expected_key, HTTPException)
        fmt = req.output_format.lower().strip()
        try:
            profile = tts.get_voice(req.voice)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        try:
            with tempfile.TemporaryDirectory(prefix="khmer_api_") as tmpdir:
                out_path = Path(tmpdir) / f"speech.{fmt}"
                t0 = time.perf_counter()
                tts.speak(
                    req.text,
                    voice=req.voice,
                    output=out_path,
                    output_format=fmt,
                    style=req.style.strip() if req.style else None,
                    pitch_semitones=req.pitch_semitones,
                    speed=req.speed,
                    loudness_norm=req.loudness_norm,
                    inference_timesteps=req.inference_timesteps,
                    retry_badcase=req.retry_badcase,
                    cfg_value=req.cfg_value,
                    seed=req.seed,
                )
                elapsed = time.perf_counter() - t0
                audio_bytes = out_path.read_bytes()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return Response(
            content=audio_bytes,
            media_type=_MIME_TYPES.get(fmt, "audio/wav"),
            headers={
                "Content-Disposition": f'inline; filename="{req.voice}.{fmt}"',
                "X-Elapsed-Seconds": f"{elapsed:.2f}",
                "X-Voice-Mode": profile.cloning_mode,
                "X-Backend": tts.backend.name,
            },
        )

    @app.post("/clone")
    async def clone_voice(
        text: Annotated[str, Form()],
        ref_audio: Annotated[UploadFile, File()],
        ref_text: Annotated[str, Form()] = "",
        style: Annotated[str, Form()] = "",
        pitch_semitones: Annotated[float, Form()] = 0.0,
        speed: Annotated[float, Form()] = 1.0,
        loudness_norm: Annotated[bool, Form()] = False,
        output_format: Annotated[str, Form()] = "wav",
        inference_timesteps: Annotated[int, Form()] = 6,
        retry_badcase: Annotated[bool, Form()] = False,
        cfg_value: Annotated[float, Form()] = 2.0,
        x_api_key: Annotated[str | None, Header()] = None,
    ) -> Response:
        _check_api_key(x_api_key, expected_key, HTTPException)
        fmt = output_format.lower().strip()
        if fmt not in _MIME_TYPES:
            raise HTTPException(status_code=400, detail=f"Unsupported format: {fmt}")

        suffix = Path(ref_audio.filename or "ref.wav").suffix.lower() or ".wav"
        try:
            with tempfile.TemporaryDirectory(prefix="khmer_clone_api_") as tmpdir:
                ref_path = Path(tmpdir) / f"reference{suffix}"
                ref_path.write_bytes(await ref_audio.read())
                out_path = Path(tmpdir) / f"cloned.{fmt}"
                t0 = time.perf_counter()
                tts.speak(
                    text,
                    voice=None,
                    ref_audio=ref_path,
                    ref_text=ref_text.strip() or None,
                    output=out_path,
                    output_format=fmt,
                    style=style.strip() or None,
                    pitch_semitones=pitch_semitones,
                    speed=speed,
                    loudness_norm=loudness_norm,
                    inference_timesteps=inference_timesteps,
                    retry_badcase=retry_badcase,
                    cfg_value=cfg_value,
                )
                elapsed = time.perf_counter() - t0
                audio_bytes = out_path.read_bytes()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        mode = "ultimate_clone" if ref_text.strip() else "controllable_clone"
        return Response(
            content=audio_bytes,
            media_type=_MIME_TYPES[fmt],
            headers={
                "Content-Disposition": f'inline; filename="cloned.{fmt}"',
                "X-Elapsed-Seconds": f"{elapsed:.2f}",
                "X-Voice-Mode": mode,
                "X-Backend": tts.backend.name,
            },
        )

    @app.post("/voices")
    async def add_voice(
        name: Annotated[str, Form()],
        audio: Annotated[UploadFile, File()],
        transcript: Annotated[str, Form()] = "",
        display_name: Annotated[str, Form()] = "",
        description: Annotated[str, Form()] = "",
        gender: Annotated[str, Form()] = "",
        x_api_key: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        _check_api_key(x_api_key, expected_key, HTTPException)
        suffix = Path(audio.filename or "voice.wav").suffix.lower() or ".wav"
        try:
            with tempfile.TemporaryDirectory(prefix="khmer_add_voice_") as tmpdir:
                tmp_audio = Path(tmpdir) / f"upload{suffix}"
                tmp_audio.write_bytes(await audio.read())
                profile = tts.add_voice(
                    name,
                    audio_path=tmp_audio,
                    transcript=transcript,
                    display_name=display_name,
                    description=description,
                    gender=gender,
                )
        except (ValueError, FileExistsError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"voice": profile.to_dict()}

    return app


def run_api_server(
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    backend: str = DEFAULT_BACKEND,
    model_id: str = DEFAULT_VOXCPM_MODEL_ID,
    voices_dir: Path | str | None = None,
    load_denoiser: bool = False,
    api_key: str | None = None,
) -> None:
    """Start the Uvicorn server hosting the Khmer Voice REST API."""
    try:
        import uvicorn
    except ImportError as exc:
        raise ImportError(
            "uvicorn is required to serve the REST API.\n"
            'Install with: pip install "khmer-voice[api]"'
        ) from exc

    app = create_api_app(
        backend=backend,
        model_id=model_id,
        voices_dir=voices_dir,
        load_denoiser=load_denoiser,
        api_key=api_key,
    )
    uvicorn.run(app, host=host, port=port)
