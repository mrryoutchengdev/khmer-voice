# Voice Presets (`voices/`)

This directory stores character voice presets for `khmer-voice`.

Each preset consists of:
- `<name>.wav` — Reference audio clip (mono, 16 kHz or 24/48 kHz, 5–15 seconds, clean speech with minimal background noise)
- `<name>.txt` — Exact UTF-8 Khmer transcript matching what is spoken in `<name>.wav`
- Optional entry in `profiles.json` — Display name, natural-language voice description (used by VoxCPM2 Voice Design fallback), default style, pitch, and speed.

## Built-in Presets

| Preset ID | Style | Audio File | Transcript File |
| :--- | :--- | :--- | :--- |
| `male_deep` | Deep, calm, serious male voice | `male_deep.wav` | `male_deep.txt` |
| `female_light` | Light, bright, friendly female voice | `female_light.wav` | `female_light.txt` |

> **Important Note on Placeholder Audio:**
> The included `male_deep.wav` and `female_light.wav` files are valid 16 kHz silent placeholder WAVs so this repository stays lightweight and immediately testable.
>
> - **Automatic Voice Design fallback:** When `khmer-voice` detects a silent/placeholder WAV, it automatically switches VoxCPM2 to **Voice Design** mode using the preset's `description` in `profiles.json`.
> - **To activate true Voice Cloning:**
>   1. Replace `male_deep.wav` and `female_light.wav` with real Khmer speech recordings (5–15 s, WAV/FLAC/MP3 converted to mono WAV), and update `male_deep.txt` / `female_light.txt` to match **verbatim** what is spoken in each recording.
>   2. Or run `python scripts/generate_sample_voices.py` on a GPU machine to synthesize reference WAVs automatically via VoxCPM2 Voice Design.
>   3. Or upload custom voices directly in the Gradio Web UI (`python app.py` → **Manage Voices** tab).

## Recording Tips for Best Cloning Fidelity

- Speak clearly at a steady pace in a quiet room (no music, echo, or fan noise).
- Keep clips between **5 and 15 seconds** (1–2 natural sentences).
- Trim long leading/trailing silence.
- Make sure the `.txt` transcript matches the recording **word for word**, including punctuation.
- Only clone voices that you own or have explicit permission to use.
