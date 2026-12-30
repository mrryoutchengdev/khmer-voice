"""Command-line interface for khmer-voice."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from khmer_voice import __version__
from khmer_voice.config import DEFAULT_BACKEND, DEFAULT_VOICE, DEFAULT_VOXCPM_MODEL_ID
from khmer_voice.tts import KhmerTTS
from khmer_voice.voices import VoiceManager


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="khmer-voice",
        description="Custom Khmer Text-to-Speech (TTS) & Voice Cloning CLI.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # speak
    speak_p = sub.add_parser("speak", help="Synthesize Khmer text to an audio file.")
    speak_p.add_argument("text", help="Khmer text to synthesize.")
    speak_p.add_argument("-v", "--voice", default=DEFAULT_VOICE, help=f"Voice preset (default: {DEFAULT_VOICE}).")
    speak_p.add_argument("-o", "--output", default="out.wav", help="Output file path (wav/mp3/flac/ogg).")
    speak_p.add_argument("--ref-audio", default=None, help="Ad-hoc reference audio file for one-shot cloning.")
    speak_p.add_argument("--ref-text", default=None, help="Exact transcript for the reference audio.")
    speak_p.add_argument("--style", default=None, help="Optional VoxCPM2 style instruction.")
    speak_p.add_argument("--pitch", type=float, default=None, help="Pitch shift in semitones (-12 to +12).")
    speak_p.add_argument("--speed", type=float, default=None, help="Speed multiplier (0.25 to 4.0).")
    speak_p.add_argument("--loudnorm", action="store_true", help="Normalize output loudness.")
    speak_p.add_argument("--cfg", type=float, default=2.0, help="CFG guidance scale (default: 2.0).")
    speak_p.add_argument("--steps", type=int, default=10, help="Inference timesteps (default: 10).")
    speak_p.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
    speak_p.add_argument("--backend", default=DEFAULT_BACKEND, help="Backend: voxcpm2, f5tts, or mock.")
    speak_p.add_argument("--model", default=DEFAULT_VOXCPM_MODEL_ID, help="Hugging Face model ID or local path.")
    speak_p.add_argument("--voices-dir", default=None, help="Custom voices/ directory path.")
    speak_p.add_argument("--load-denoiser", action="store_true", help="Load optional VoxCPM2 denoiser.")

    # voices
    voices_p = sub.add_parser("voices", help="Manage character voice presets.")
    voices_p.add_argument("--voices-dir", default=None, help="Custom voices/ directory path.")
    vsub = voices_p.add_subparsers(dest="voices_command", required=True)

    list_p = vsub.add_parser("list", help="List available voice presets.")
    list_p.add_argument("--json", action="store_true", help="Output JSON.")

    info_p = vsub.add_parser("info", help="Show details for a voice preset.")
    info_p.add_argument("name", help="Preset name.")

    add_p = vsub.add_parser("add", help="Add or update a custom voice preset.")
    add_p.add_argument("name", help="Preset identifier (e.g. narrator_male).")
    add_p.add_argument("--audio", required=True, help="Path to reference audio file.")
    add_p.add_argument("--transcript", default="", help="Exact Khmer transcript text.")
    add_p.add_argument("--transcript-file", default=None, help="Path to UTF-8 file containing the transcript.")
    add_p.add_argument("--display-name", default="", help="Human-friendly display name.")
    add_p.add_argument("--description", default="", help="Natural-language voice description.")
    add_p.add_argument("--gender", default="", help="Optional gender tag (male/female).")
    add_p.add_argument("--pitch", type=float, default=0.0, help="Default pitch shift in semitones.")
    add_p.add_argument("--speed", type=float, default=1.0, help="Default speed multiplier.")

    rm_p = vsub.add_parser("remove", help="Delete a voice preset.")
    rm_p.add_argument("name", help="Preset name to delete.")

    # serve
    serve_p = sub.add_parser("serve", help="Launch the Gradio Web UI.")
    serve_p.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1).")
    serve_p.add_argument("--port", type=int, default=7860, help="Server port (default: 7860).")
    serve_p.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    serve_p.add_argument("--backend", default=DEFAULT_BACKEND, help="Backend: voxcpm2, f5tts, or mock.")
    serve_p.add_argument("--model", default=DEFAULT_VOXCPM_MODEL_ID, help="Hugging Face model ID or local path.")
    serve_p.add_argument("--voices-dir", default=None, help="Custom voices/ directory path.")

    # api
    api_p = sub.add_parser("api", help="Launch the FastAPI REST server (for Android APK & bots).")
    api_p.add_argument("--host", default="0.0.0.0", help="Server host (default: 0.0.0.0).")
    api_p.add_argument("--port", type=int, default=8000, help="Server port (default: 8000).")
    api_p.add_argument("--api-key", default=None, help="Optional API key (or set KHMER_VOICE_API_KEY).")
    api_p.add_argument("--backend", default=DEFAULT_BACKEND, help="Backend: voxcpm2, f5tts, or mock.")
    api_p.add_argument("--model", default=DEFAULT_VOXCPM_MODEL_ID, help="Hugging Face model ID or local path.")
    api_p.add_argument("--voices-dir", default=None, help="Custom voices/ directory path.")
    api_p.add_argument("--load-denoiser", action="store_true", help="Load optional VoxCPM2 denoiser.")

    return parser


def _handle_voices(args: argparse.Namespace) -> int:
    from khmer_voice.config import resolve_default_voices_dir

    vdir = Path(args.voices_dir) if args.voices_dir else resolve_default_voices_dir()
    manager = VoiceManager(vdir)

    if args.voices_command == "list":
        profiles = manager.list_profiles()
        if args.json:
            print(json.dumps([p.to_dict() for p in profiles], ensure_ascii=False, indent=2))
            return 0
        if not profiles:
            print(f"No voices found in {manager.voices_dir}")
            return 0
        print(f"Voices in {manager.voices_dir}:")
        for p in profiles:
            status = "ready (clone)" if p.has_reference_audio else f"fallback ({p.cloning_mode})"
            print(f"  - {p.name:<16} {p.display_name:<26} [{status}]")
        return 0

    if args.voices_command == "info":
        profile = manager.get_profile(args.name)
        print(json.dumps(profile.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.voices_command == "add":
        transcript = args.transcript
        if args.transcript_file:
            transcript = Path(args.transcript_file).read_text(encoding="utf-8").strip()
        profile = manager.add_profile(
            args.name,
            audio_path=args.audio,
            transcript=transcript,
            display_name=args.display_name,
            description=args.description,
            gender=args.gender,
            default_pitch_semitones=args.pitch,
            default_speed=args.speed,
        )
        print(f"Saved voice preset {profile.name!r} ({profile.cloning_mode}) in {manager.voices_dir}")
        return 0

    if args.voices_command == "remove":
        removed = manager.remove_profile(args.name)
        if removed:
            print(f"Removed voice preset {args.name!r}.")
            return 0
        print(f"Voice preset {args.name!r} not found.", file=sys.stderr)
        return 1

    return 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "voices":
        return _handle_voices(args)

    if args.command == "speak":
        tts = KhmerTTS(
            model_id=args.model,
            backend=args.backend,
            voices_dir=args.voices_dir,
            load_denoiser=args.load_denoiser,
        )
        out_path = tts.speak(
            args.text,
            voice=args.voice,
            output=args.output,
            ref_audio=args.ref_audio,
            ref_text=args.ref_text,
            pitch_semitones=args.pitch,
            speed=args.speed,
            style=args.style,
            loudness_norm=args.loudnorm,
            cfg_value=args.cfg,
            inference_timesteps=args.steps,
            seed=args.seed,
        )
        print(f"Saved synthesized audio to: {out_path}")
        return 0

    if args.command == "serve":
        from khmer_voice.ui import build_app, launch_app

        demo = build_app(
            backend=args.backend,
            model_id=args.model,
            voices_dir=args.voices_dir,
        )
        launch_app(
            demo,
            server_name=args.host,
            server_port=args.port,
            share=args.share,
        )
        return 0

    if args.command == "api":
        from khmer_voice.api import run_api_server

        run_api_server(
            host=args.host,
            port=args.port,
            backend=args.backend,
            model_id=args.model,
            voices_dir=args.voices_dir,
            load_denoiser=args.load_denoiser,
            api_key=args.api_key,
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
