"""Download a ready-made, free Khmer speech dataset from Hugging Face into
``raw_audio/*.wav`` + ``transcripts.csv`` ready for ``prepare_khmer_dataset.py build``.

Supported shortcuts (all verified open-license Khmer datasets):
  - ``openslr42``        : ``phonsobon/openslr42-khmer-male`` (~4 h, 1 male speaker, CC-BY-SA-4.0)
  - ``voxpocket_preview``: ``muyleanging/VoxPocket-TTS-Khmer-Data-Preview`` (200 designed-voice clips, CC-BY-SA-4.0)
  - ``nxkmer_tts_450``   : ``NTQAI/nxkmer-tts-450`` (456 h, 38 speakers, 48 kHz, CC-BY-4.0, auto-approved gated)
  - ``ddd_cultural``     : ``Digital-Divide-Data/khmer-speech-dataset`` (728 h, 12 speakers, CC-BY-SA-4.0)

Uses streaming + ``Audio(decode=False)`` so you can grab just e.g. 500–2,000 clips
or 1 single speaker in minutes without downloading 100+ GB or requiring TorchCodec!
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
from pathlib import Path
from typing import Any

PRESETS: dict[str, dict[str, str]] = {
    "openslr42": {
        "repo": "phonsobon/openslr42-khmer-male",
        "license": "CC-BY-SA-4.0",
        "note": "OpenSLR SLR42 (male speaker, ~4h, 2,906 clips) — credit OpenSLR SLR42 authors.",
        "text_col": "text",
        "speaker_col": "",
        "default_speaker": "openslr42_male",
        "split": "train",
    },
    "voxpocket_preview": {
        "repo": "muyleanging/VoxPocket-TTS-Khmer-Data-Preview",
        "license": "CC-BY-SA-4.0",
        "note": "VoxPocket public preview (200 AI designed-voice clips: audio, text, voice_description, style, part, duration) — credit Ing Muyleang.",
        "text_col": "text",
        "speaker_col": "voice_description",
        "default_speaker": "voxpocket",
        "split": "train",
    },
    "nxkmer_tts_450": {
        "repo": "NTQAI/nxkmer-tts-450",
        "license": "CC-BY-4.0",
        "note": "NTQAI NXKMER TTS 450 (456h, 38 speakers, 48 kHz) — auto-approved HF gate (needs HF_TOKEN).",
        "text_col": "text",
        "speaker_col": "speaker",
        "default_speaker": "nxkmer",
        "split": "train",
    },
    "ddd_cultural": {
        "repo": "Digital-Divide-Data/khmer-speech-dataset",
        "license": "CC-BY-SA-4.0",
        "note": "Digital Divide Data Khmer ASR Cultural Dataset (728h, 12 speakers) — credit DDD.",
        "text_col": "text",
        "speaker_col": "speaker",
        "default_speaker": "ddd",
        "split": "train",
    },
}


def _safe_id(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip()).strip("_.")
    return cleaned or "spk"


def _extract_audio_bytes_and_ext(audio_field: Any, token: str | None = None) -> tuple[bytes, str] | None:
    if isinstance(audio_field, dict):
        raw = audio_field.get("bytes")
        path = str(audio_field.get("path") or "")
        ext = Path(path).suffix.lower() if path else ".wav"
        if ext not in (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a"):
            ext = ".wav"
        if raw:
            return bytes(raw), ext
        if path.startswith("hf://datasets/"):
            rel = path.removeprefix("hf://datasets/")
            parts = rel.split("/", 2)
            if len(parts) == 3:
                from huggingface_hub import hf_hub_download

                repo_part = f"{parts[0]}/{parts[1].split('@')[0]}"
                rev = parts[1].split("@")[1] if "@" in parts[1] else "main"
                local = hf_hub_download(
                    repo_id=repo_part, filename=parts[2], repo_type="dataset", revision=rev, token=token
                )
                return Path(local).read_bytes(), Path(parts[2]).suffix.lower() or ext
        if path and Path(path).is_file():
            return Path(path).read_bytes(), ext
    return None


def _pick_first(row: dict[str, Any], candidates: tuple[str, ...]) -> str:
    for c in candidates:
        val = row.get(c)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def download_hf_dataset(
    preset_key: str,
    out_dir: Path,
    split: str,
    max_clips: int,
    max_minutes: float,
    speaker_filter: str,
    repo_override: str = "",
) -> dict[str, Any]:
    from datasets import Audio, load_dataset

    cfg = PRESETS[preset_key]
    repo_id = repo_override.strip() or cfg["repo"]
    active_split = split.strip() or cfg["split"]
    token = os.getenv("HF_TOKEN") or None

    raw_dir = out_dir / "raw_audio"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "transcripts.csv"

    print(f"Streaming {repo_id} (split={active_split}, license={cfg['license']}) ...", flush=True)
    print(f"Attribution: {cfg['note']}", flush=True)

    ds = load_dataset(repo_id, split=active_split, streaming=True, token=token)
    # Disable automatic TorchCodec decoding so embedded FLAC/WAV bytes work everywhere.
    if hasattr(ds, "features") and ds.features and "audio" in ds.features:
        ds = ds.cast_column("audio", Audio(decode=False))

    rows: list[tuple[str, str, str]] = []
    seen_speakers: dict[str, int] = {}
    est_sec = 0.0
    scanned = 0
    max_sec = max_minutes * 60.0 if max_minutes > 0 else 0.0

    try:
        import soundfile as sf
    except ImportError:
        sf = None

    for item in ds:
        scanned += 1
        text = _pick_first(item, (cfg["text_col"], "sentence", "sentences", "transcript", "transcription"))
        if not text:
            continue

        spk_raw = (
            _pick_first(item, (cfg["speaker_col"], "speaker", "speaker_id", "speakerid", "client_id"))
            if cfg["speaker_col"]
            else cfg["default_speaker"]
        )
        spk = _safe_id(spk_raw or cfg["default_speaker"])[:32].rstrip("_.")
        if speaker_filter and spk.lower() != _safe_id(speaker_filter)[:32].rstrip("_.").lower():
            continue

        audio_info = _extract_audio_bytes_and_ext(item.get("audio"), token=token)
        if audio_info is None:
            continue
        raw_bytes, ext = audio_info

        # Estimate duration cleanly (metadata field first, then soundfile header).
        dur = 0.0
        for dcol in ("duration_seconds", "duration"):
            if item.get(dcol):
                try:
                    dur = float(item[dcol])
                    break
                except (TypeError, ValueError):
                    pass
        if dur <= 0.0 and sf is not None:
            try:
                info = sf.info(io.BytesIO(raw_bytes))
                dur = float(info.duration)
            except Exception:
                dur = 0.0

        idx = len(rows) + 1
        fname = f"{spk}_{idx:05d}{ext}"
        (raw_dir / fname).write_bytes(raw_bytes)
        rows.append((fname, spk, text))
        seen_speakers[spk] = seen_speakers.get(spk, 0) + 1
        est_sec += dur if dur > 0.0 else 4.0

        if max_clips > 0 and len(rows) % max(1, max_clips // 10) == 0:
            pct = min(99, int((len(rows) * 100) / max_clips))
            print(f"[{pct:3d}%] saved {len(rows)}/{max_clips} clips (~{est_sec / 60.0:.1f} min)", flush=True)
        elif len(rows) % 100 == 0:
            print(f"  saved {len(rows)} clips (~{est_sec / 60.0:.1f} min, scanned {scanned})", flush=True)

        if max_clips > 0 and len(rows) >= max_clips:
            break
        if max_sec > 0.0 and est_sec >= max_sec:
            break

    if not rows:
        raise SystemExit(
            f"No clips matched from {repo_id} (speaker_filter={speaker_filter!r}, scanned={scanned})."
        )

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "speaker", "text"])
        w.writerows(rows)

    print(
        f"[100%] Done! {len(rows)} clips (~{est_sec / 60.0:.1f} min) | "
        f"speakers={len(seen_speakers)} | csv={out_csv}",
        flush=True,
    )
    return {
        "repo": repo_id,
        "license": cfg["license"],
        "clips": len(rows),
        "est_minutes": round(est_sec / 60.0, 2),
        "speakers": seen_speakers,
        "raw_audio_dir": str(raw_dir),
        "transcripts_csv": str(out_csv),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stream/download free Khmer speech datasets from Hugging Face."
    )
    ap.add_argument("--preset", choices=sorted(PRESETS), default="openslr42")
    ap.add_argument("--repo", default="", help="Optional override Hugging Face dataset repo ID.")
    ap.add_argument("--split", default="", help="Dataset split (default: train).")
    ap.add_argument("--out", required=True, help="Output folder (writes raw_audio/ + transcripts.csv).")
    ap.add_argument("--speaker", default="", help="Optional single speaker ID filter.")
    ap.add_argument("--max-clips", type=int, default=600, help="Max clips to save (0 = unlimited).")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="Max estimated minutes (0 = unlimited).")
    args = ap.parse_args()

    download_hf_dataset(
        preset_key=args.preset,
        out_dir=Path(args.out).expanduser().resolve(),
        split=args.split,
        max_clips=args.max_clips,
        max_minutes=args.max_minutes,
        speaker_filter=args.speaker,
        repo_override=args.repo,
    )


if __name__ == "__main__":
    main()
