# khmer-voice (សំឡេងខ្មែរ)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/khmer-voice/blob/main/notebooks/khmer_voice_colab.ipynb)
[![Voice Casting Board](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/khmer-voice/blob/main/notebooks/voice_casting_board_colab.ipynb)
[![VoxPocket Story Studio](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/khmer-voice/blob/main/notebooks/voxpocket_story_colab.ipynb)
[![Train Custom Voice](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrryoutchengdev/khmer-voice/blob/main/notebooks/train_custom_khmer_vits.ipynb)
[![PyPI version](https://img.shields.io/pypi/v/khmer-voice.svg)](https://pypi.org/project/khmer-voice/)
[![GitHub](https://img.shields.io/badge/GitHub-mrryoutchengdev%2Fkhmer--voice-blue?logo=github)](https://github.com/mrryoutchengdev/khmer-voice)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A production-ready Python toolkit for custom **Khmer Text-to-Speech (TTS)** and **Voice Cloning**, powered by **[VoxCPM2](https://github.com/OpenBMB/VoxCPM)** (`openbmb/VoxCPM2`, Apache-2.0, native Khmer support, 48 kHz output) with an optional **[F5-TTS Khmer](https://huggingface.co/REaksaa/F5-TTS-Khmer)** backend adapter.

---

## Features

- **Simple Python API** — One-line synthesis with `KhmerTTS().speak(...)`.
- **Two Built-in Character Presets (`voices/`)**:
  - `male_deep` (`voices/male_deep.wav` + `voices/male_deep.txt`) — Deep, serious, calm male voice.
  - `female_light` (`voices/female_light.wav` + `voices/female_light.txt`) — Light, bright, friendly female voice.
- **Smart Cloning & Fallback** — Automatically uses:
  1. **Ultimate Cloning** (`reference_wav_path` + `prompt_wav_path` + `prompt_text`) when a real reference clip and exact Khmer transcript are provided.
  2. **Controllable Cloning** (`reference_wav_path` + optional style prompt) when only a reference clip is provided.
  3. **Voice Design fallback** (`(description)text`) when a preset's `.wav` is still a silent placeholder.
- **Tone & Pacing Controls** — Pitch shifting (semitones), speed/tempo adjustment, and loudness normalization via **FFmpeg** (with automatic NumPy fallback when FFmpeg is absent), plus WAV / FLAC / OGG / MP3 export (`pydub`).
- **Gradio Web UI (`app.py`)** — Compatible with Gradio 6.x (and 5.x), featuring Khmer typography, preset switching, pitch/speed sliders, one-shot cloning, and voice preset uploads/management.
- **CLI (`khmer-voice`)** — `speak`, `voices list|info|add|remove`, and `serve`.
- **Pip-installable from GitHub** — Includes `pyproject.toml`, `setup.py`, and `requirements.txt`.

---

## Project Structure

```text
khmer-voice/
├── khmer_voice/
│   ├── __init__.py              # Public exports (KhmerTTS, VoiceManager, ...)
│   ├── config.py                # TTSConfig, SynthesisOptions, voices dir resolution
│   ├── voices.py                # VoiceProfile, VoiceManager, placeholder detection
│   ├── audio.py                 # FFmpeg pitch/speed/loudnorm & pydub/sf export
│   ├── tts.py                   # High-level KhmerTTS API (speak, synthesize, batch, stream)
│   ├── cli.py                   # `khmer-voice` CLI entry point
│   ├── ui.py                    # Gradio Web UI (used by app.py & `khmer-voice serve`)
│   ├── backends/
│   │   ├── base.py              # Abstract TTSBackend
│   │   ├── voxcpm_backend.py    # Default VoxCPM2 backend (48 kHz, Khmer-ready)
│   │   ├── f5tts_backend.py     # Optional F5-TTS Khmer checkpoint adapter
│   │   └── mock_backend.py      # Explicit opt-in backend for offline CI/tests
│   └── _default_voices/         # Packaged preset metadata fallback for remote pip installs
├── voices/
│   ├── male_deep.wav            # Placeholder WAV (replace with 5–15 s real recording)
│   ├── male_deep.txt            # Exact Khmer transcript for male_deep
│   ├── female_light.wav         # Placeholder WAV (replace with 5–15 s real recording)
│   ├── female_light.txt         # Exact Khmer transcript for female_light
│   ├── profiles.json            # Display names, descriptions, style defaults
│   └── README.md                # Recording & replacement instructions
├── scripts/
│   ├── download_hf_khmer_dataset.py  # Shortcut loader for free open Khmer HF datasets
│   ├── generate_synthetic_dataset.py # Zero-recording VoxCPM2 Voice Design + anchor-lock dataset generator
│   ├── prepare_khmer_dataset.py # Custom Khmer VITS dataset tool (split / build / validate)
│   ├── export_custom_vits_onnx.py # Export trained G_latest.pt -> APK-compatible dynamic ONNX
│   └── generate_sample_voices.py # Optional VoxCPM2 Voice Design preset generator
├── dataset_starter/
│   ├── transcripts_template.csv # 30 ready-to-record Khmer storytelling sentences
│   └── RECORDING_GUIDE_KM.md    # Step-by-step Khmer guide (Record -> Colab -> APK)
├── notebooks/
│   ├── khmer_voice_colab.ipynb  # Ready-to-run Google Colab TTS & cloning notebook
│   ├── voice_casting_board_colab.ipynb # Audition 200 preview voices & assign roles (elder/child/hero/etc.)
│   ├── voxpocket_story_colab.ipynb # 44.1 kHz Khmer storytelling studio (VoxPocket v6.3, 11 styles)
│   └── train_custom_khmer_vits.ipynb # Train custom Khmer voice model (VITS -> ONNX)
├── tests/
│   ├── test_voices.py
│   ├── test_audio.py
│   ├── test_tts.py
│   └── test_cli.py
├── .github/workflows/ci.yml     # Lint, pytest, and wheel/sdist build checks
├── app.py                       # Gradio Web UI launcher
├── pyproject.toml
├── setup.py
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## Quick Start

### Python API

```python
from khmer_voice import KhmerTTS

tts = KhmerTTS()
tts.speak("សួស្តី", voice="male_deep", output="out.wav")

# With pitch/speed tuning (heavier/deeper tone, slightly slower)
tts.speak(
    "សូមស្វាគមន៍មកកាន់ប្រទេសកម្ពុជា!",
    voice="male_deep",
    output="welcome_deep.mp3",
    pitch_semitones=-2.0,
    speed=0.95,
    loudness_norm=True,
)

# Light, friendly preset
tts.speak("សួស្តីចា៎! តើថ្ងៃនេះអ្នកសុខសប្បាយជាទេ?", voice="female_light", output="hello_light.wav")

# One-shot voice cloning without creating a preset
tts.speak(
    "នេះជាសំឡេងដែលបានចម្លង។",
    voice=None,
    ref_audio="path/to/speaker.wav",
    ref_text="អត្ថបទត្រូវនឹងសំឡេងគំរូ",
    output="cloned.wav",
)
```

### Gradio Web UI

```bash
python app.py
# or from anywhere after pip install:
khmer-voice serve --host 127.0.0.1 --port 7860
```

### CLI

```bash
khmer-voice voices list
khmer-voice speak "សួស្តី" -v male_deep -o out.wav --pitch -2 --speed 0.95
khmer-voice voices add narrator --audio my_voice.wav --transcript "សួស្តីអ្នកទាំងអស់គ្នា"
```

### Optional: F5-TTS Khmer Backend

If you have downloaded a fine-tuned Khmer F5-TTS checkpoint (such as `REaksaa/F5-TTS-Khmer`):

```python
from khmer_voice import KhmerTTS

tts = KhmerTTS(
    backend="f5tts",
    f5_ckpt_path="checkpoints/model.safetensors",
    f5_vocab_path="checkpoints/vocab.txt",
)
tts.speak("សួស្តី", voice="male_deep", output="out_f5.wav")
```

### REST API Server (for Android APK, Telegram Bots, etc.)

```bash
pip install "khmer-voice[api]"   # included automatically in "khmer-voice[all]"
khmer-voice api --host 0.0.0.0 --port 8000
```

Endpoints: `GET /health`, `GET /voices`, `POST /speak`, `POST /clone`, `POST /voices`. Set `KHMER_VOICE_API_KEY` (or `--api-key`) to require an `X-API-Key` header.

### Android APK (`android/`) — 100% Offline 2-Character Mode!

Download the latest ready-to-install **`khmer-voice.apk`** directly from [GitHub Releases](https://github.com/mrryoutchengdev/khmer-voice/releases/latest).

- **Exactly 2 Real Offline Characters (1 Male + 1 Female, No Colab, No Server!):** Download **`2-Voice Pack (khmer_multi_v1.onnx, 22.05 kHz, ~115 MB)`** once to switch instantly between:
  - **ប្រុស (Male)** — `m-adt2-0002` (9.64h training audio, 22.05 kHz)
  - **ស្រី (Female)** — `f-adt2-0002` (8.51h training audio, 22.05 kHz)
  - Exported from **`Lykheang/khmer_vits_tts_v1`** (36.6h Khmer ASR Cultural Dataset by Digital Divide Data, **CC-BY-SA-4.0**) with **native neural speed scaling (`length_scale`)**, multi-sentence pauses, and built-in **Khmer numeral/currency/percent normalizer** (`KhmerTextNormalizer.kt`).
- **1-Tap Heavy / Normal / Light Tone Options:** Switch between **`ធ្ងន់` (Deep/Heavy: -2.0 st, 0.95x)**, **`ធម្មជាតិ` (Normal: 0.0 st, 1.00x)**, and **`ស្រាល` (Light/Soft: +2.0 st, 1.05x)** with **neural VITS speed compensation** (so deep/light voices keep natural speaking speed!) and **4-point Catmull-Rom cubic resampling**.
- **On-Device Studio Mastering (`AudioMastering.kt`):** Tuned VITS smoothness (`noise_scale=0.50`, `noise_scale_w=0.60`, `length_scale=1.05`), 75 Hz high-pass, warmth + 3.2 kHz Khmer clarity EQ, 7.5 kHz de-harsh shelf, RMS loudness normalization (`0.17`), soft limiter, silence trimming, and click-free fades — toggleable directly in the app.
- **Full Automatic Story Cast Mode (`DialogueScript.kt`):** Switch to **`សន្ទនា / សាច់រឿង`** to produce complete multi-character Khmer stories offline (all 6 real speakers from `khmer_multi_v1.onnx`, zero extra download!):
  - **Built-in Distinct Roles:** `អ្នកនិទាន` (Narrator), `តួឯកប្រុស` (Lead Male), `តួឯកស្រី` (Lead Female), `តួរងប្រុស` (Supporting Male), `តួរងស្រី` (Supporting Female), `តួកាច` (Villain), `លោកតា`/`ប៉ា` (Elder Male), `លោកយាយ`/`ម៉ែ` (Elder Female), `ក្មេងប្រុស` (Boy), and `ក្មេងស្រី` (Girl).
  - **Auto-Cast for Custom Names & Raw Stories (`អូតូរៀបតួអង្គ`):** Custom character names (e.g., `សុខ:`, `បូផា:`, `វិសាល:`) automatically receive consistent distinct voices throughout the story, narration sentences route to `អ្នកនិទាន`, and mood tags (`[ធ្ងន់]`, `[តឹង]`, `[ខឹង]`, `[ស្រាល]`) layer cleanly with snappy interruption pauses for arguing scenes.
  - **6 Genre / Format Presets (`StoryPreset.kt`):** `រឿងនិទាន` (Storytelling), `ផតខាស` (Podcast), `រឿងឈ្លោះ / ភាគ` (Drama), `រឿងខ្មោច / អាថ៌កំបាំង` (Horror), `ព័ត៌មាន / ចំណេះដឹង` (News), and `រឿងកុមារ / អប់រំ` (Kids) — each tunes pace, pitch, smoothness, turn-taking pauses, and includes a matching 1-tap sample script!
- **One-Click Model Workflows (GitHub Actions):**
  - `export_multi_vits_onnx.yml` (`scripts/export_multi_vits_onnx.py`) — dynamic multi-speaker VITS ONNX export + verification.
  - `mirror_hf_model.yml` (`scripts/repackage_onnx_model.py`) — female model mirror & HF model card refresh.
  - `export_male_onnx.yml` (`scripts/export_male_onnx.py`) — legacy 16 kHz male ONNX export.
- **Optional Remote Voice Cloning:** Expand **Optional: Remote Server / Voice Cloning (VoxCPM2)** inside the app only if you want 2B VoxCPM2 custom voice cloning via a GPU PC (`khmer-voice api`) or Google Colab tunnel.

---

## Step-by-Step Setup, GitHub Push, and Pip Install

### 1. Test Locally

**Requirements:** Python 3.10–3.12 (required by `voxcpm`), FFmpeg (recommended for pitch/speed & MP3 export), and an NVIDIA GPU with >= 8 GB VRAM (or Apple Silicon M-series with >= 16 GB unified memory; CPU also works but is slower).

> **Using Python 3.13+ (including newer Google Colab runtimes)?** Create an isolated Python 3.12 environment with [`uv`](https://docs.astral.sh/uv/):
> ```bash
> pip install uv
> uv venv --python 3.12 .venv
> uv pip install --python .venv/bin/python "khmer-voice[all]"
> ```

```bash
# Enter the project directory
cd khmer-voice

# Create and activate a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1

# Install system FFmpeg (if not already installed)
# Ubuntu/Debian:
sudo apt-get update && sudo apt-get install -y ffmpeg
# macOS:
# brew install ffmpeg

# Install package + dev tools & run automated tests (fast, no 2B model download)
pip install -e ".[dev]"
pytest

# Offline smoke test with the mock backend
khmer-voice speak "សួស្តី" -v male_deep --backend mock -o /tmp/mock_test.wav

# Install full runtime (PyTorch + VoxCPM2 + Gradio Web UI)
# Tip: On CUDA GPUs, install the matching PyTorch wheel first if needed:
# pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# (Optional) Replace placeholder WAVs with real Khmer recordings, OR generate them:
python scripts/generate_sample_voices.py --seed 42

# Test real synthesis & launch the Gradio Web UI
python -c 'from khmer_voice import KhmerTTS; tts = KhmerTTS(); tts.speak("សួស្តី", voice="male_deep", output="out.wav")'
python app.py
```

### 2. Push to GitHub

1. Create an empty repository named `khmer-voice` on GitHub (do **not** initialize with README/LICENSE since they already exist locally).
2. Run:

```bash
cd khmer-voice
git init -b main
git add .
git commit -m "Initial commit: khmer-voice TTS & voice cloning toolkit"
git remote add origin https://github.com/mrryoutchengdev/khmer-voice.git
git push -u origin main
```

### 3. Install via `pip` from GitHub

```bash
# Core package (lightweight; install voxcpm/gradio separately)
pip install git+https://github.com/mrryoutchengdev/khmer-voice.git

# Full installation (VoxCPM2 + Gradio Web UI)
pip install "khmer-voice[all] @ git+https://github.com/mrryoutchengdev/khmer-voice.git"

# Verify installation
python -c "from khmer_voice import KhmerTTS; print(KhmerTTS().list_voices())"
khmer-voice --version
```

### 4. Publish to PyPI (`pip install khmer-voice`)

This repository includes `.github/workflows/publish.yml` configured for **PyPI Trusted Publishing (OIDC)** — no API tokens needed in GitHub Secrets.

1. **Register a Pending Publisher on [PyPI](https://pypi.org/manage/account/publishing/):**
   - PyPI Project Name: `khmer-voice`
   - Owner: `mrryoutchengdev`
   - Repository: `khmer-voice`
   - Workflow name: `publish.yml`
   - Environment name: `pypi`
   *(Optional: do the same on [TestPyPI](https://test.pypi.org/manage/account/publishing/) with environment name `testpypi`.)*
2. **Create a GitHub Release** (e.g., tag `v0.1.0`) — GitHub Actions automatically builds, runs `twine check --strict dist/*`, and publishes to PyPI.
3. **Or upload manually from your machine:**

```bash
python -m pip install --upgrade build twine
rm -rf dist/
python -m build
twine check --strict dist/*
twine upload dist/*
```

Once published, anyone can install with:

```bash
pip install "khmer-voice[all]"
```

---

## Voice Profile Notes & Ethics

- The bundled `voices/male_deep.wav` and `voices/female_light.wav` are **silent 16 kHz placeholders** so the repo stays lightweight. Replace them with clean 5–15 s mono recordings matching `voices/male_deep.txt` and `voices/female_light.txt` (or run `scripts/generate_sample_voices.py`). See [`voices/README.md`](voices/README.md) for recording tips.
- Only clone voices that you own or have explicit permission to use. Clearly label AI-generated speech where appropriate.

## License

MIT License — see [LICENSE](LICENSE). The underlying `openbmb/VoxCPM2` model is licensed under Apache-2.0.
