"""Gradio Web UI for khmer-voice (compatible with Gradio 6.x and 5.x)."""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path
from typing import Any

from khmer_voice import KhmerTTS, __version__, ffmpeg_available
from khmer_voice.config import DEFAULT_BACKEND, DEFAULT_VOXCPM_MODEL_ID, resolve_default_voices_dir

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Khmer:wght@400;500;600;700&display=swap');
.khmer-text textarea, .khmer-text input, .khmer-font {
    font-family: 'Noto Sans Khmer', 'Khmer OS Battambang', 'Khmer OS', system-ui, sans-serif !important;
    font-size: 1.05rem !important;
    line-height: 1.7 !important;
}
.kv-header {
    text-align: center;
    padding: 0.75rem 0 0.25rem;
}
.kv-header h1 {
    margin-bottom: 0.25rem;
}
"""

KHMER_SAMPLES = [
    ["សួស្តី! សូមស្វាគមន៍មកកាន់ប្រព័ន្ធបម្លែងអត្ថបទខ្មែរទៅជាសំឡេង។", "male_deep", 0.0, 1.0],
    ["សួស្តីចា៎! តើថ្ងៃនេះអ្នកសុខសប្បាយជាទេ?", "female_light", 0.0, 1.0],
    ["ប្រទេសកម្ពុជា មានវប្បធម៌ និងប្រាសាទបុរាណដ៏ស្រស់ស្អាតជាច្រើន។", "male_deep", -1.5, 0.95],
    ["អរគុណច្រើនសម្រាប់ការគាំទ្រ និងការប្រើប្រាស់កម្មវិធីនេះ!", "female_light", 1.0, 1.05],
]


def _gradio_major_version(gr: Any) -> int:
    try:
        return int(str(getattr(gr, "__version__", "6")).split(".")[0])
    except ValueError:
        return 6


def _device_summary() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"CUDA ({torch.cuda.get_device_name(0)})"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "Apple Silicon (MPS)"
        return "CPU (PyTorch installed)"
    except ImportError:
        return "PyTorch not installed yet (install `voxcpm` for GPU inference)"


def build_app(
    *,
    backend: str = DEFAULT_BACKEND,
    model_id: str = DEFAULT_VOXCPM_MODEL_ID,
    voices_dir: Path | str | None = None,
    load_denoiser: bool = False,
) -> Any:
    """Create and return the configured Gradio Blocks interface."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(
            "Gradio is required to launch the Web UI.\n"
            'Install it with: pip install "gradio>=6.0.0,<7.0.0"  (or pip install -e ".[ui]")'
        ) from exc

    resolved_voices = Path(voices_dir) if voices_dir else resolve_default_voices_dir()
    tts = KhmerTTS(
        model_id=model_id,
        backend=backend,
        voices_dir=resolved_voices,
        load_denoiser=load_denoiser,
    )

    def _voice_choices() -> list[tuple[str, str]]:
        choices: list[tuple[str, str]] = []
        for profile in tts.voices.list_profiles():
            tag = "clone" if profile.has_reference_audio else profile.cloning_mode
            choices.append((f"{profile.display_name} [{tag}]", profile.name))
        return choices

    def _voice_table_rows() -> list[list[str]]:
        rows: list[list[str]] = []
        for profile in tts.voices.list_profiles():
            rows.append(
                [
                    profile.name,
                    profile.display_name,
                    profile.cloning_mode,
                    "Yes" if profile.has_reference_audio else "Placeholder / None",
                    profile.transcript[:80] + ("…" if len(profile.transcript) > 80 else ""),
                ]
            )
        return rows

    def _profile_preview(voice_name: str) -> tuple[str | None, str]:
        if not voice_name:
            return None, ""
        try:
            profile = tts.get_voice(voice_name)
        except KeyError:
            return None, f"Voice `{voice_name}` not found."
        audio_file = str(profile.audio_path) if profile.has_reference_audio else None
        status = (
            f"**Mode:** `{profile.cloning_mode}` | **Audio:** "
            + ("Real reference clip" if profile.has_reference_audio else "Placeholder (Voice Design fallback)")
        )
        if profile.transcript:
            status += f"\n\n**Transcript:** {profile.transcript}"
        if profile.description:
            status += f"\n\n**Description:** {profile.description}"
        return audio_file, status

    def _generate_preset(
        text: str,
        voice_name: str,
        style: str,
        pitch: float,
        speed: float,
        loudnorm: bool,
        output_format: str,
        cfg_value: float,
        steps: int,
        seed: float,
        normalize_tn: bool,
        denoise: bool,
        retry_badcase: bool,
    ) -> tuple[str | None, str]:
        if not text or not text.strip():
            return None, "Please enter Khmer text to synthesize."
        try:
            ext = output_format.lower().strip()
            with tempfile.NamedTemporaryFile(
                prefix="khmer_voice_", suffix=f".{ext}", delete=False
            ) as tmp:
                out_path = Path(tmp.name)

            parsed_seed = int(seed) if seed is not None and int(seed) >= 0 else None
            t0 = time.perf_counter()
            saved = tts.speak(
                text,
                voice=voice_name,
                output=out_path,
                output_format=ext,
                style=style.strip() or None,
                pitch_semitones=float(pitch),
                speed=float(speed),
                loudness_norm=bool(loudnorm),
                cfg_value=float(cfg_value),
                inference_timesteps=int(steps),
                seed=parsed_seed,
                normalize=bool(normalize_tn),
                denoise=bool(denoise),
                retry_badcase=bool(retry_badcase),
            )
            elapsed = time.perf_counter() - t0
            profile = tts.get_voice(voice_name)
            return (
                str(saved),
                f"Generated with **{profile.display_name}** (`{profile.cloning_mode}`, backend: `{tts.backend.name}`) "
                f"in **`{elapsed:.1f}s`** | steps: `{int(steps)}`, pitch: `{pitch:+.1f} st`, speed: `{speed:.2f}x`",
            )
        except Exception as exc:
            return None, f"Error: {exc}"

    def _generate_oneshot(
        text: str,
        ref_audio: str | None,
        ref_text: str,
        style: str,
        pitch: float,
        speed: float,
        loudnorm: bool,
        output_format: str,
        cfg_value: float,
        steps: int,
        retry_badcase: bool,
    ) -> tuple[str | None, str]:
        if not text or not text.strip():
            return None, "Please enter Khmer text to synthesize."
        if not ref_audio:
            return None, "Please upload or record a reference audio clip."
        try:
            ext = output_format.lower().strip()
            with tempfile.NamedTemporaryFile(
                prefix="khmer_clone_", suffix=f".{ext}", delete=False
            ) as tmp:
                out_path = Path(tmp.name)
            t0 = time.perf_counter()
            saved = tts.speak(
                text,
                voice=None,
                ref_audio=ref_audio,
                ref_text=ref_text.strip() or None,
                output=out_path,
                output_format=ext,
                style=style.strip() or None,
                pitch_semitones=float(pitch),
                speed=float(speed),
                loudness_norm=bool(loudnorm),
                cfg_value=float(cfg_value),
                inference_timesteps=int(steps),
                retry_badcase=bool(retry_badcase),
            )
            elapsed = time.perf_counter() - t0
            mode = "ultimate_clone" if ref_text.strip() else "controllable_clone"
            return (
                str(saved),
                f"Cloned speech generated (`{mode}`, backend: `{tts.backend.name}`) "
                f"in **`{elapsed:.1f}s`** | steps: `{int(steps)}`.",
            )
        except Exception as exc:
            return None, f"Error: {exc}"

    def _add_voice(
        name: str,
        display_name: str,
        audio_path: str | None,
        transcript: str,
        description: str,
        gender: str,
        default_pitch: float,
        default_speed: float,
    ) -> tuple[str, Any, Any, list[list[str]]]:
        if not name or not name.strip():
            msg = "Please provide a voice ID (e.g. `narrator_calm`)."
            return msg, gr.update(), gr.update(), _voice_table_rows()
        if not audio_path and not description.strip():
            msg = "Upload a reference audio file (or provide a Voice Design description)."
            return msg, gr.update(), gr.update(), _voice_table_rows()
        try:
            profile = tts.add_voice(
                name.strip(),
                audio_path=audio_path,
                transcript=transcript,
                display_name=display_name,
                description=description,
                gender=gender,
                default_pitch_semitones=float(default_pitch),
                default_speed=float(default_speed),
            )
            choices = _voice_choices()
            return (
                f"Saved voice preset **`{profile.name}`** (`{profile.cloning_mode}`).",
                gr.update(choices=choices, value=profile.name),
                gr.update(choices=[c[1] for c in choices], value=profile.name),
                _voice_table_rows(),
            )
        except Exception as exc:
            return f"Error: {exc}", gr.update(), gr.update(), _voice_table_rows()

    def _delete_voice(name: str) -> tuple[str, Any, Any, list[list[str]]]:
        if not name:
            return "Select a voice to remove.", gr.update(), gr.update(), _voice_table_rows()
        try:
            removed = tts.remove_voice(name)
            choices = _voice_choices()
            new_val = choices[0][1] if choices else None
            msg = f"Removed voice **`{name}`**." if removed else f"Voice **`{name}`** not found."
            return (
                msg,
                gr.update(choices=choices, value=new_val),
                gr.update(choices=[c[1] for c in choices], value=new_val),
                _voice_table_rows(),
            )
        except Exception as exc:
            return f"Error: {exc}", gr.update(), gr.update(), _voice_table_rows()

    initial_choices = _voice_choices()
    default_voice = initial_choices[0][1] if initial_choices else None
    blocks_kwargs: dict[str, Any] = {"title": "Khmer Voice TTS"}
    if _gradio_major_version(gr) < 6:
        blocks_kwargs["css"] = CUSTOM_CSS
        blocks_kwargs["theme"] = gr.themes.Soft()

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            """
            <div class="kv-header">
              <h1>Khmer Voice (សំឡេងខ្មែរ)</h1>
              <p>Open-source Khmer Text-to-Speech &amp; Voice Cloning powered by <strong>VoxCPM2</strong></p>
            </div>
            """
        )

        with gr.Tabs():
            # Tab 1: Preset Synthesis
            with gr.Tab("Synthesize"):
                with gr.Row():
                    with gr.Column(scale=3):
                        text_in = gr.Textbox(
                            label="Khmer Text (អត្ថបទខ្មែរ)",
                            placeholder="សួស្តី! សូមវាយបញ្ចូលអត្ថបទខ្មែរនៅទីនេះ...",
                            lines=5,
                            elem_classes=["khmer-text"],
                        )
                        voice_dd = gr.Dropdown(
                            label="Character Preset",
                            choices=initial_choices,
                            value=default_voice,
                        )
                        style_in = gr.Textbox(
                            label="Style / Emotion Cue (optional)",
                            placeholder="e.g. warm, slow, dramatic, cheerful",
                        )
                        with gr.Row():
                            pitch_sl = gr.Slider(
                                minimum=-12.0,
                                maximum=12.0,
                                step=0.5,
                                value=0.0,
                                label="Pitch (semitones: − deeper, + lighter)",
                            )
                            speed_sl = gr.Slider(
                                minimum=0.5,
                                maximum=2.0,
                                step=0.05,
                                value=1.0,
                                label="Speed (×)",
                            )
                        with gr.Row():
                            format_dd = gr.Dropdown(
                                label="Format",
                                choices=["wav", "flac", "ogg", "mp3"],
                                value="wav",
                            )
                            loudnorm_cb = gr.Checkbox(label="Loudness Normalize", value=False)

                        with gr.Accordion("Advanced Generation Settings", open=False):
                            with gr.Row():
                                cfg_sl = gr.Slider(1.0, 4.0, value=2.0, step=0.1, label="CFG Scale")
                                steps_sl = gr.Slider(4, 32, value=6, step=1, label="Diffusion Steps (4 = fastest)")
                                seed_num = gr.Number(value=-1, label="Seed (-1 = random)", precision=0)
                            with gr.Row():
                                retry_cb = gr.Checkbox(label="Retry Bad Cases (slower)", value=False)
                                tn_cb = gr.Checkbox(label="External Text Normalization (wetext)", value=False)
                                denoise_cb = gr.Checkbox(label="Denoise Reference Audio", value=False)

                        speak_btn = gr.Button("Generate Speech", variant="primary")

                    with gr.Column(scale=2):
                        audio_out = gr.Audio(label="Generated Speech", type="filepath")
                        status_out = gr.Markdown("Ready.")
                        with gr.Accordion("Selected Voice Preset Details", open=True):
                            preset_audio_preview = gr.Audio(
                                label="Reference Clip", type="filepath", interactive=False
                            )
                            preset_info = gr.Markdown()

                gr.Examples(
                    examples=KHMER_SAMPLES,
                    inputs=[text_in, voice_dd, pitch_sl, speed_sl],
                    label="Quick Khmer Examples",
                )

                voice_dd.change(
                    fn=_profile_preview,
                    inputs=[voice_dd],
                    outputs=[preset_audio_preview, preset_info],
                )
                demo.load(
                    fn=_profile_preview,
                    inputs=[voice_dd],
                    outputs=[preset_audio_preview, preset_info],
                )
                speak_btn.click(
                    fn=_generate_preset,
                    inputs=[
                        text_in,
                        voice_dd,
                        style_in,
                        pitch_sl,
                        speed_sl,
                        loudnorm_cb,
                        format_dd,
                        cfg_sl,
                        steps_sl,
                        seed_num,
                        tn_cb,
                        denoise_cb,
                        retry_cb,
                    ],
                    outputs=[audio_out, status_out],
                )

            # Tab 2: One-Shot Clone
            with gr.Tab("One-Shot Clone"):
                with gr.Row():
                    with gr.Column(scale=3):
                        clone_text = gr.Textbox(
                            label="Target Khmer Text",
                            placeholder="សួស្តី! នេះជាសំឡេងដែលបានចម្លង។",
                            lines=4,
                            elem_classes=["khmer-text"],
                        )
                        clone_ref_audio = gr.Audio(
                            label="Reference Audio (upload or record 5–15 s)",
                            sources=["upload", "microphone"],
                            type="filepath",
                        )
                        clone_ref_text = gr.Textbox(
                            label="Exact Transcript of Reference Audio (recommended for Ultimate Cloning)",
                            placeholder="សូមសរសេរអ្វីដែលបាននិយាយក្នុងសំឡេងគំរូ...",
                            lines=2,
                            elem_classes=["khmer-text"],
                        )
                        clone_style = gr.Textbox(
                            label="Style Cue (used when transcript is empty)",
                            placeholder="e.g. calm, cheerful, news anchor",
                        )
                        with gr.Row():
                            clone_pitch = gr.Slider(-12.0, 12.0, step=0.5, value=0.0, label="Pitch (semitones)")
                            clone_speed = gr.Slider(0.5, 2.0, step=0.05, value=1.0, label="Speed (×)")
                        with gr.Row():
                            clone_format = gr.Dropdown(["wav", "flac", "ogg", "mp3"], value="wav", label="Format")
                            clone_loudnorm = gr.Checkbox(label="Loudness Normalize", value=False)
                        with gr.Row():
                            clone_cfg = gr.Slider(1.0, 4.0, value=2.0, step=0.1, label="CFG Scale")
                            clone_steps = gr.Slider(4, 32, value=6, step=1, label="Diffusion Steps (4 = fastest)")
                            clone_retry_cb = gr.Checkbox(label="Retry Bad Cases", value=False)
                        clone_btn = gr.Button("Clone & Speak", variant="primary")
                    with gr.Column(scale=2):
                        clone_out = gr.Audio(label="Cloned Output", type="filepath")
                        clone_status = gr.Markdown("Upload a reference voice clip to clone.")

                clone_btn.click(
                    fn=_generate_oneshot,
                    inputs=[
                        clone_text,
                        clone_ref_audio,
                        clone_ref_text,
                        clone_style,
                        clone_pitch,
                        clone_speed,
                        clone_loudnorm,
                        clone_format,
                        clone_cfg,
                        clone_steps,
                        clone_retry_cb,
                    ],
                    outputs=[clone_out, clone_status],
                )

            # Tab 3: Manage Voices
            with gr.Tab("Manage Voices"):
                voices_table = gr.Dataframe(
                    headers=["ID", "Display Name", "Mode", "Reference Audio", "Transcript Preview"],
                    value=_voice_table_rows(),
                    interactive=False,
                    label="Installed Voice Presets",
                )
                gr.Markdown("### Add or Update a Voice Preset")
                with gr.Row():
                    new_id = gr.Textbox(label="Voice ID", placeholder="e.g. narrator_male")
                    new_display = gr.Textbox(label="Display Name", placeholder="e.g. Narrator (សំឡេងនិទាន)")
                    new_gender = gr.Dropdown(["male", "female", "other", ""], value="", label="Gender")
                new_audio = gr.Audio(
                    label="Reference Audio (5–15 s clean mono WAV/MP3/FLAC)",
                    sources=["upload", "microphone"],
                    type="filepath",
                )
                new_transcript = gr.Textbox(
                    label="Exact Khmer Transcript",
                    placeholder="សូមសរសេរអត្ថបទត្រូវនឹងសំឡេងគំរូ...",
                    lines=2,
                    elem_classes=["khmer-text"],
                )
                new_desc = gr.Textbox(
                    label="Voice Description (used as Voice Design fallback)",
                    placeholder="e.g. A warm, articulate adult male voice for documentaries",
                )
                with gr.Row():
                    new_pitch = gr.Slider(-12.0, 12.0, step=0.5, value=0.0, label="Default Pitch (st)")
                    new_speed = gr.Slider(0.5, 2.0, step=0.05, value=1.0, label="Default Speed (×)")
                add_btn = gr.Button("Save Voice Preset", variant="primary")

                gr.Markdown("### Remove a Voice Preset")
                with gr.Row():
                    rm_dd = gr.Dropdown(
                        label="Preset to Delete",
                        choices=[c[1] for c in initial_choices],
                        value=default_voice,
                    )
                    rm_btn = gr.Button("Delete Preset", variant="stop")

                manage_status = gr.Markdown()

                add_btn.click(
                    fn=_add_voice,
                    inputs=[
                        new_id,
                        new_display,
                        new_audio,
                        new_transcript,
                        new_desc,
                        new_gender,
                        new_pitch,
                        new_speed,
                    ],
                    outputs=[manage_status, voice_dd, rm_dd, voices_table],
                )
                rm_btn.click(
                    fn=_delete_voice,
                    inputs=[rm_dd],
                    outputs=[manage_status, voice_dd, rm_dd, voices_table],
                )

            # Tab 4: System Info
            with gr.Tab("System Info"):
                ff_status = "Installed" if ffmpeg_available() else "Not found on PATH (fallback active)"
                gr.Markdown(
                    f"""
                    ### Environment Summary
                    - **Package Version:** `khmer-voice {__version__}`
                    - **Active Backend:** `{tts.backend.name}`
                    - **Model ID:** `{tts.config.model_id}`
                    - **Voices Directory:** `{tts.config.voices_dir}`
                    - **Compute Device:** `{_device_summary()}`
                    - **FFmpeg Status:** `{ff_status}`

                    ### Usage Note
                    Only clone voices that you own or have explicit permission to use.
                    AI-generated speech should be clearly labeled where appropriate.
                    """
                )

    return demo


def launch_app(
    demo: Any,
    *,
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    share: bool = False,
) -> None:
    """Launch the Gradio app with Gradio 6.x / 5.x compatibility."""
    import gradio as gr

    launch_kwargs: dict[str, Any] = {
        "server_name": server_name,
        "server_port": server_port,
        "share": share,
    }
    if _gradio_major_version(gr) >= 6:
        launch_kwargs["css"] = CUSTOM_CSS
        launch_kwargs["theme"] = gr.themes.Soft()

    if hasattr(demo, "queue"):
        demo.queue(default_concurrency_limit=1)
    demo.launch(**launch_kwargs)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Launch Khmer Voice Gradio Web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--backend", default=DEFAULT_BACKEND)
    parser.add_argument("--model", default=DEFAULT_VOXCPM_MODEL_ID)
    parser.add_argument("--voices-dir", default=None)
    parser.add_argument("--load-denoiser", action="store_true")
    args = parser.parse_args()

    demo = build_app(
        backend=args.backend,
        model_id=args.model,
        voices_dir=args.voices_dir,
        load_denoiser=args.load_denoiser,
    )
    launch_app(demo, server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    _main()
