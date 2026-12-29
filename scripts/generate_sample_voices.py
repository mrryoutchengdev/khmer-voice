"""Generate real reference WAV files for built-in presets using VoxCPM2 Voice Design.

Run this script on a GPU machine after installing `voxcpm` to replace the silent
placeholder files in `voices/male_deep.wav` and `voices/female_light.wav` with
synthesized reference clips matching `voices/*.txt`.

Usage:
    python scripts/generate_sample_voices.py
    python scripts/generate_sample_voices.py --model openbmb/VoxCPM2 --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path

from khmer_voice import KhmerTTS
from khmer_voice.config import DEFAULT_VOXCPM_MODEL_ID


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize preset reference WAVs via VoxCPM2 Voice Design.")
    parser.add_argument("--voices-dir", default="voices", help="Target voices directory.")
    parser.add_argument("--model", default=DEFAULT_VOXCPM_MODEL_ID, help="VoxCPM2 model ID.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for reproducible presets.")
    parser.add_argument("--steps", type=int, default=16, help="Diffusion steps.")
    args = parser.parse_args()

    voices_dir = Path(args.voices_dir).resolve()
    tts = KhmerTTS(
        model_id=args.model,
        backend="voxcpm2",
        voices_dir=voices_dir,
        auto_voice_design_fallback=True,
    )

    for preset in ("male_deep", "female_light"):
        profile = tts.get_voice(preset)
        if not profile.transcript:
            print(f"Skipping {preset}: no transcript found.")
            continue
        out_path = voices_dir / f"{preset}.wav"
        print(f"Generating {out_path.name} from description: {profile.description}")
        # Force Voice Design by passing a VoiceProfile with audio_path=None
        design_profile = type(profile)(
            name=profile.name,
            display_name=profile.display_name,
            description=profile.description,
            language=profile.language,
            gender=profile.gender,
            audio_path=None,
            transcript="",
            default_style=profile.default_style,
        )
        tts.speak(
            profile.transcript,
            voice=design_profile,
            output=out_path,
            inference_timesteps=args.steps,
            seed=args.seed,
        )
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
