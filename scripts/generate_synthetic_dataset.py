"""Auto-generate a consistent Khmer TTS training dataset with ZERO voice recording.

Uses **Teacher -> Student Synthetic Distillation** powered by ``openbmb/VoxCPM2``
(Apache-2.0) — the same concept behind modern compact TTS datasets:
  1. **Anchor Clip (Voice Design)**: Describes a brand-new fictional voice in plain
     English (no real person's audio needed) and synthesizes ``anchor.wav`` once.
  2. **Anchor-Locked Synthesis**: Uses ``anchor.wav`` + its exact Khmer transcript
     as the continuation/reference prompt for every sentence in your script so ALL
     generated clips sound like the **exact same consistent character**.
  3. **Resumable + Progress %**: Skips clips already saved on disk (safe for Colab
     reconnects) and prints clear ``[XX%]`` progress after every utterance.
  4. **Plug-and-Play**: Outputs ``raw_audio/*.wav`` + ``transcripts.csv`` directly
     compatible with ``scripts/prepare_khmer_dataset.py build``.

Use only AI-designed voices or voices you have explicit permission to use.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import wave
from pathlib import Path
from typing import Any

# Ready-to-use fictional Khmer storytelling voice descriptions for Voice Design.
VOICE_PRESETS: dict[str, str] = {
    "narrator_male": (
        "A warm mature Cambodian male storyteller, deep calm resonant voice, "
        "clear Khmer diction, gentle audiobook narration pace, studio quiet room"
    ),
    "prince_male": (
        "A gentle young adult Cambodian male hero, clear sincere warm voice, "
        "expressive folktale storytelling tone, clean studio audio"
    ),
    "princess_female": (
        "A soft graceful young Cambodian woman, warm sweet clear voice, "
        "calm expressive storytelling tone, clean studio audio"
    ),
    "romance_female": (
        "A tender warm young Cambodian female narrator, intimate soft soothing voice, "
        "slow romantic storytelling pace, clean studio audio"
    ),
    "elder_male": (
        "A wise older Cambodian grandfather, deep steady warm voice, "
        "slow respectful storytelling pace, clean studio audio"
    ),
    "villain_male": (
        "A dramatic stern adult Cambodian male antagonist, dark low firm voice, "
        "intense theatrical delivery, clean studio audio"
    ),
}

DEFAULT_ANCHOR_TEXT = "កាលពីព្រេងនាយ នៅក្នុងភូមិដ៏ស្ងប់ស្ងាត់មួយ មានរឿងរ៉ាវដ៏អស្ចារ្យបានកើតឡើង។"


def _ensure_torch_jit_script_compat() -> None:
    """No-op ``torch.jit.script`` shim for PyTorch 2.16+ compatibility with VoxCPM2."""
    try:
        import torch
    except ImportError:
        return
    jit_mod = getattr(torch, "jit", None)
    if jit_mod is None or hasattr(jit_mod, "script"):
        return

    def _noop_script(obj: Any = None, *_args: Any, **_kwargs: Any) -> Any:
        return (lambda fn: fn) if obj is None else obj

    jit_mod.script = _noop_script


def _safe_id(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_.")
    return cleaned or "synthetic_voice"


def _write_pcm16_wav(path: Path, samples: Any, sample_rate: int) -> float:
    import array

    path.parent.mkdir(parents=True, exist_ok=True)
    # Works for both numpy arrays and plain Python sequences (for --mock mode).
    flat: list[float] = []
    if hasattr(samples, "tolist"):
        raw = samples.tolist()
        if raw and isinstance(raw[0], list):
            for row in raw:
                flat.extend(float(v) for v in row)
        else:
            flat = [float(v) for v in raw]
    else:
        flat = [float(v) for v in samples]

    peak = max((abs(v) for v in flat), default=0.0)
    gain = (0.95 / peak) if peak > 0.99 else 1.0
    pcm = array.array(
        "h",
        (max(-32768, min(32767, int(round(v * gain * 32767.0)))) for v in flat),
    )
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return len(flat) / float(sample_rate)


def load_sentences(path: Path, default_speaker: str) -> list[tuple[str, str, str]]:
    """Load ``(filename, speaker, text)`` rows from CSV/TSV/pipe TXT or plain lines."""
    raw_lines = [ln.strip() for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    if not raw_lines:
        raise SystemExit(f"Input file is empty: {path}")

    spk_safe = _safe_id(default_speaker)
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        delim = "\t" if suffix == ".tsv" else ","
        rows: list[tuple[str, str, str]] = []
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter=delim)
            fields = [c.lower().strip() for c in (reader.fieldnames or [])]
            if "text" in fields:
                f_map = {c.lower().strip(): c for c in (reader.fieldnames or [])}
                text_col = f_map["text"]
                file_col = f_map.get("file") or f_map.get("filename")
                spk_col = f_map.get("speaker")
                for idx, r in enumerate(reader, start=1):
                    tx = (r.get(text_col) or "").strip()
                    if not tx:
                        continue
                    fn = (r.get(file_col) or "").strip() if file_col else f"{spk_safe}_{idx:04d}.wav"
                    sp = _safe_id((r.get(spk_col) or spk_safe) if spk_col else spk_safe)
                    if not fn.lower().endswith(".wav"):
                        fn = f"{Path(fn).stem}.wav"
                    rows.append((fn, sp, tx))
                if rows:
                    return rows

    # Pipe-delimited `file|text` or plain one-sentence-per-line text
    out: list[tuple[str, str, str]] = []
    for idx, ln in enumerate(raw_lines, start=1):
        if "|" in ln:
            parts = [p.strip() for p in ln.split("|")]
            if len(parts) >= 3 and parts[2]:
                out.append((f"{Path(parts[0]).stem}.wav", _safe_id(parts[1] or spk_safe), parts[2]))
                continue
            if len(parts) == 2 and parts[1]:
                out.append((f"{Path(parts[0]).stem}.wav", spk_safe, parts[1]))
                continue
        out.append((f"{spk_safe}_{idx:04d}.wav", spk_safe, ln))
    return out


class _MockTeacher:
    """Offline sine-wave teacher for verifying the pipeline without a GPU."""

    sample_rate = 24_000

    def synthesize(
        self,
        text: str,
        seed: int,
        anchor_wav: Path | None = None,
        anchor_text: str | None = None,
        voice_desc: str | None = None,
    ) -> tuple[list[float], int]:
        del seed, anchor_wav, anchor_text, voice_desc
        dur_s = min(6.0, max(1.6, len(text) * 0.045))
        n = int(dur_s * self.sample_rate)
        wav = [0.22 * math.sin(2.0 * math.pi * 195.0 * i / self.sample_rate) for i in range(n)]
        return wav, self.sample_rate


class _VoxCPMTeacher:
    """Real ``openbmb/VoxCPM2`` teacher supporting Voice Design + Anchor Lock cloning."""

    def __init__(self, model_id: str, cfg_value: float, timesteps: int, load_denoiser: bool) -> None:
        _ensure_torch_jit_script_compat()
        from voxcpm import VoxCPM

        print(f"Loading teacher model: {model_id} ...", flush=True)
        self.model = VoxCPM.from_pretrained(model_id, load_denoiser=load_denoiser)
        tts_model = getattr(self.model, "tts_model", None)
        sr = getattr(tts_model, "sample_rate", None)
        self.sample_rate = int(sr) if isinstance(sr, (int, float)) and sr > 0 else 48_000
        self.cfg_value = float(cfg_value)
        self.timesteps = int(timesteps)
        print(f"Teacher ready (sample_rate={self.sample_rate} Hz).", flush=True)

    def _call_generate(self, kwargs: dict[str, Any]) -> Any:
        try:
            return self.model.generate(**kwargs)
        except TypeError as exc:
            msg = str(exc)
            trimmed = dict(kwargs)
            changed = False
            for opt in ("seed", "reference_wav_path"):
                if opt in msg and opt in trimmed:
                    trimmed.pop(opt)
                    changed = True
            if changed:
                return self.model.generate(**trimmed)
            raise

    def synthesize(
        self,
        text: str,
        seed: int,
        anchor_wav: Path | None = None,
        anchor_text: str | None = None,
        voice_desc: str | None = None,
    ) -> tuple[Any, int]:
        kwargs: dict[str, Any] = {
            "cfg_value": self.cfg_value,
            "inference_timesteps": self.timesteps,
            "normalize": True,
            "denoise": False,
            "retry_badcase": True,
            "retry_badcase_max_times": 2,
            "seed": int(seed),
        }
        if anchor_wav is not None and anchor_wav.is_file():
            ref = str(anchor_wav)
            kwargs["reference_wav_path"] = ref
            if anchor_text and anchor_text.strip():
                kwargs["prompt_wav_path"] = ref
                kwargs["prompt_text"] = anchor_text.strip()
            kwargs["text"] = text
        else:
            desc = (voice_desc or VOICE_PRESETS["narrator_male"]).strip().strip("()")
            kwargs["text"] = f"({desc}){text}"
        return self._call_generate(kwargs), self.sample_rate


def generate_dataset(
    input_path: Path,
    out_dir: Path,
    speaker: str,
    voice_desc: str,
    anchor_text: str,
    model_id: str,
    cfg_value: float,
    timesteps: int,
    seed: int,
    resume: bool,
    load_denoiser: bool,
    max_clips: int,
    mock: bool,
) -> dict[str, Any]:
    rows = load_sentences(input_path, default_speaker=speaker)
    if max_clips > 0:
        rows = rows[:max_clips]
    if not rows:
        raise SystemExit("No sentences to synthesize.")

    raw_audio_dir = out_dir / "raw_audio"
    raw_audio_dir.mkdir(parents=True, exist_ok=True)
    anchor_wav = out_dir / "anchor.wav"
    out_csv = out_dir / "transcripts.csv"

    teacher: Any = (
        _MockTeacher()
        if mock
        else _VoxCPMTeacher(model_id, cfg_value=cfg_value, timesteps=timesteps, load_denoiser=load_denoiser)
    )

    # Step 1: Create or reuse anchor clip via Voice Design
    if anchor_wav.is_file() and anchor_wav.stat().st_size > 10_000 and resume:
        print(f"[ 1%] Reusing existing anchor clip: {anchor_wav}", flush=True)
    else:
        print(f"[ 1%] Designing anchor voice ({anchor_wav.name}) ...", flush=True)
        a_wav, a_sr = teacher.synthesize(anchor_text, seed=seed, voice_desc=voice_desc)
        a_dur = _write_pcm16_wav(anchor_wav, a_wav, a_sr)
        print(f"[ 3%] Anchor clip ready ({a_dur:.2f}s @ {a_sr} Hz) — voice locked!", flush=True)

    # Step 2: Generate every clip locked to anchor.wav
    generated = 0
    skipped = 0
    total_sec = 0.0
    csv_rows: list[tuple[str, str, str]] = []
    total = len(rows)

    for idx, (filename, spk, text) in enumerate(rows, start=1):
        dst = raw_audio_dir / filename
        pct = min(99, max(3, int(3 + (idx * 96) / total)))
        if resume and dst.is_file() and dst.stat().st_size > 4_000:
            skipped += 1
            csv_rows.append((filename, spk, text))
            with wave.open(str(dst), "rb") as wf:
                total_sec += wf.getnframes() / float(wf.getframerate())
            print(f"[{pct:3d}%] ({idx}/{total}) skip existing: {filename}", flush=True)
            continue

        wav, sr = teacher.synthesize(
            text=text,
            seed=seed + idx,
            anchor_wav=anchor_wav,
            anchor_text=anchor_text,
        )
        dur = _write_pcm16_wav(dst, wav, sr)
        total_sec += dur
        generated += 1
        csv_rows.append((filename, spk, text))
        print(f"[{pct:3d}%] ({idx}/{total}) saved {filename} ({dur:.2f}s)", flush=True)

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "speaker", "text"])
        w.writerows(csv_rows)

    print(
        f"[100%] Done! {len(csv_rows)} clips ({total_sec / 60.0:.2f} min) "
        f"| generated={generated}, skipped={skipped} | csv={out_csv}",
        flush=True,
    )
    return {
        "total_clips": len(csv_rows),
        "generated": generated,
        "skipped": skipped,
        "total_minutes": round(total_sec / 60.0, 2),
        "anchor_wav": str(anchor_wav),
        "raw_audio_dir": str(raw_audio_dir),
        "transcripts_csv": str(out_csv),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Auto-generate a consistent anchor-locked Khmer TTS dataset with VoxCPM2."
    )
    ap.add_argument("--input", required=True, help="CSV/TSV/pipe TXT or plain Khmer lines file.")
    ap.add_argument("--out", required=True, help="Output dataset root (writes anchor.wav, raw_audio/, transcripts.csv).")
    ap.add_argument("--speaker", default="my_voice", help="Speaker label.")
    ap.add_argument(
        "--preset",
        choices=sorted(VOICE_PRESETS),
        default="narrator_male",
        help="Built-in Voice Design preset (used if --voice-desc is omitted).",
    )
    ap.add_argument("--voice-desc", default="", help="Custom English Voice Design description.")
    ap.add_argument("--anchor-text", default=DEFAULT_ANCHOR_TEXT, help="Khmer text spoken in anchor.wav.")
    ap.add_argument("--model-id", default="openbmb/VoxCPM2")
    ap.add_argument("--cfg-value", type=float, default=2.0)
    ap.add_argument("--timesteps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-clips", type=int, default=0, help="Limit clips (0 = all).")
    ap.add_argument("--no-resume", action="store_true", help="Regenerate existing WAV files.")
    ap.add_argument("--load-denoiser", action="store_true")
    ap.add_argument("--mock", action="store_true", help="Generate sine-wave clips offline for testing.")
    args = ap.parse_args()

    voice_desc = args.voice_desc.strip() or VOICE_PRESETS[args.preset]
    generate_dataset(
        input_path=Path(args.input).expanduser().resolve(),
        out_dir=Path(args.out).expanduser().resolve(),
        speaker=args.speaker,
        voice_desc=voice_desc,
        anchor_text=args.anchor_text.strip() or DEFAULT_ANCHOR_TEXT,
        model_id=args.model_id,
        cfg_value=args.cfg_value,
        timesteps=args.timesteps,
        seed=args.seed,
        resume=not args.no_resume,
        load_denoiser=args.load_denoiser,
        max_clips=args.max_clips,
        mock=args.mock,
    )


if __name__ == "__main__":
    main()
