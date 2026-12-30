"""Prepare and validate custom Khmer TTS datasets for ``khmer-vits`` (VITS -> ONNX).

Subcommands:
  - ``split``: Split one or more long recordings (e.g. storytelling voiceovers)
    into 2–12 s mono 22,050 Hz WAV clips on natural silences using FFmpeg,
    generating a draft ``transcripts.csv`` template ready to fill in.
  - ``build``: Convert raw audio clips + transcript table (CSV / TSV / pipe TXT)
    into the exact directory layout expected by ``khmer-vits prepare``:
      * ``<out>/metadata.csv`` (columns: ``file,speaker,text``)
      * ``<out>/data/<speaker>/<utt_id>.wav`` (22,050 Hz, mono, 16-bit PCM)
      * ``<out>/dataset_report.json`` (hours, clip counts, dropped reasons, chars)
  - ``validate``: Inspect an already-prepared dataset folder (counts, duration,
    missing files, Khmer character coverage) without rewriting audio.

Uses FFmpeg when available (supports WAV/MP3/M4A/FLAC/OGG/OPUS + ``silencedetect``)
and includes a pure-Python fallback for uncompressed 16-bit PCM WAV files so
``build`` and ``validate`` also run in minimal environments / CI.
"""

from __future__ import annotations

import argparse
import array
import csv
import json
import math
import re
import shutil
import subprocess
import sys
import unicodedata
import wave
from collections import Counter
from pathlib import Path
from typing import Any

TARGET_SR = 22_050
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a"}
INVISIBLE_CHARS = {"\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\u00ad", "\u17b4", "\u17b5"}
TEXT_COLS = (
    "text",
    "sentence",
    "sentences",
    "transcript",
    "transcription",
    "utterance",
    "khmer",
    "label",
)
FILE_COLS = (
    "file",
    "filename",
    "path",
    "audio",
    "wav",
    "id",
    "uttid",
    "utteranceid",
    "audioid",
    "sentenceid",
    "fileid",
)
SPK_COLS = ("speaker", "speakerid", "spkid", "spk", "voiceid", "speakername")


def _norm_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _pick_col(cols: list[str], candidates: tuple[str, ...]) -> str | None:
    mapped = {_norm_key(c): c for c in cols if c}
    for cand in candidates:
        if cand in mapped:
            return mapped[cand]
    return None


def clean_khmer_transcript(text: str) -> str:
    """Apply basic Unicode NFC cleanup while keeping Khmer letters & punctuation."""
    nfc = unicodedata.normalize("NFC", text or "")
    out = "".join(ch for ch in nfc if ch not in INVISIBLE_CHARS)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def safe_id(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem.strip()).strip("_.")
    return cleaned or "utt"


def read_transcript_rows(path: Path, default_speaker: str) -> list[dict[str, str]]:
    """Read CSV, TSV, or pipe-delimited TXT transcript mappings."""
    raw_lines = [
        ln for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()
    ]
    if not raw_lines:
        return []

    first = raw_lines[0]
    delim = max((",", "\t", ";", "|"), key=first.count)
    # Detect whether the first line is a header or direct `file|text` data.
    header_fields = [c.strip() for c in next(csv.reader([first], delimiter=delim))]
    has_header = (
        _pick_col(header_fields, TEXT_COLS) is not None
        or _pick_col(header_fields, FILE_COLS) is not None
    )

    rows: list[dict[str, str]] = []
    if has_header:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter=delim)
            cols = list(reader.fieldnames or [])
            fcol = _pick_col(cols, FILE_COLS)
            tcol = _pick_col(cols, TEXT_COLS)
            scol = _pick_col(cols, SPK_COLS)
            if not fcol or not tcol:
                raise SystemExit(
                    f"Transcript header in {path} must include file & text columns. Found: {cols}"
                )
            for r in reader:
                fn = (r.get(fcol) or "").strip()
                tx = (r.get(tcol) or "").strip()
                sp = (r.get(scol) or "").strip() if scol else default_speaker
                if fn and tx:
                    rows.append({"file": fn, "speaker": safe_id(sp or default_speaker), "text": tx})
    else:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f, delimiter=delim)
            for parts in reader:
                if len(parts) < 2:
                    continue
                if len(parts) >= 3:
                    fn, sp, tx = parts[0].strip(), parts[1].strip(), parts[2].strip()
                else:
                    fn, sp, tx = parts[0].strip(), default_speaker, parts[1].strip()
                if fn and tx:
                    rows.append({"file": fn, "speaker": safe_id(sp or default_speaker), "text": tx})
    return rows


def resolve_audio_path(audio_dir: Path, ref: str, index_by_stem: dict[str, Path]) -> Path | None:
    cand = (audio_dir / ref).resolve()
    if cand.is_file():
        return cand
    p = Path(ref)
    if p.is_file():
        return p.resolve()
    by_name = audio_dir / p.name
    if by_name.is_file():
        return by_name.resolve()
    return index_by_stem.get(p.stem.lower())


def index_audio_files(audio_dir: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for p in sorted(audio_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            out.setdefault(p.stem.lower(), p.resolve())
    return out


def _trim_and_norm_pcm16(
    samples: array.array,
    sr: int,
    trim_db: float = 40.0,
    trim_margin_sec: float = 0.08,
    target_dbfs: float = -20.0,
) -> array.array:
    """Trim leading/trailing silence and RMS-normalize int16 mono PCM."""
    n = len(samples)
    if n == 0:
        return samples
    peak = max(abs(s) for s in samples)
    if peak <= 1:
        return array.array("h")

    thresh = max(32.0, peak * (10.0 ** (-trim_db / 20.0)))
    start = 0
    while start < n and abs(samples[start]) < thresh:
        start += 1
    if start >= n:
        return array.array("h")
    end = n - 1
    while end > start and abs(samples[end]) < thresh:
        end -= 1

    pad = int(sr * trim_margin_sec)
    s_idx = max(0, start - pad)
    e_idx = min(n, end + 1 + pad)
    trimmed = samples[s_idx:e_idx]
    if not trimmed:
        return array.array("h")

    # RMS normalization (target -20 dBFS = ~0.10 full scale) with safe peak ceiling
    sq = sum((float(x) / 32768.0) ** 2 for x in trimmed)
    rms = math.sqrt(sq / len(trimmed))
    target_rms = 10.0 ** (target_dbfs / 20.0)
    if rms > 1e-5:
        gain = min(target_rms / rms, 8.0)
        peak_norm = max(abs(x) / 32768.0 for x in trimmed)
        if peak_norm * gain > 0.95:
            gain = 0.95 / peak_norm
        out = array.array(
            "h",
            (max(-32768, min(32767, int(round(x * gain)))) for x in trimmed),
        )
        return out
    return array.array("h", trimmed)


def _resample_linear(samples: array.array, src_sr: int, dst_sr: int) -> array.array:
    if src_sr == dst_sr or len(samples) < 2:
        return samples
    ratio = src_sr / dst_sr
    new_len = max(1, int(round(len(samples) / ratio)))
    out = array.array("h")
    max_i = len(samples) - 1
    for i in range(new_len):
        pos = i * ratio
        i0 = min(int(pos), max_i)
        i1 = min(i0 + 1, max_i)
        t = pos - i0
        val = samples[i0] * (1.0 - t) + samples[i1] * t
        out.append(max(-32768, min(32767, int(round(val)))))
    return out


def convert_to_wav_22k(
    src: Path,
    dst: Path,
    target_sr: int = TARGET_SR,
    trim_db: float = 40.0,
    target_dbfs: float = -20.0,
) -> float:
    """Convert audio clip to 22,050 Hz mono 16-bit PCM WAV, trim silence, normalize RMS."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        tmp = dst.with_suffix(".tmp.wav")
        try:
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(src),
                    "-ac",
                    "1",
                    "-ar",
                    str(target_sr),
                    "-c:a",
                    "pcm_s16le",
                    str(tmp),
                ],
                check=True,
            )
            with wave.open(str(tmp), "rb") as wf:
                raw = wf.readframes(wf.getnframes())
                samples = array.array("h")
                samples.frombytes(raw)
        finally:
            if tmp.exists():
                tmp.unlink()
    else:
        if src.suffix.lower() != ".wav":
            raise RuntimeError(
                f"FFmpeg is required to convert non-WAV file {src.name}. Install ffmpeg first."
            )
        with wave.open(str(src), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            src_sr = wf.getframerate()
            if sw != 2:
                raise RuntimeError(f"Unsupported WAV sample width ({sw * 8}-bit) without FFmpeg: {src.name}")
            raw = wf.readframes(wf.getnframes())
            pcm = array.array("h")
            pcm.frombytes(raw)
            if sys.byteorder != "little":
                pcm.byteswap()
            if n_ch > 1:
                mono = array.array(
                    "h",
                    (
                        int(round(sum(pcm[i + c] for c in range(n_ch)) / n_ch))
                        for i in range(0, len(pcm) - (len(pcm) % n_ch), n_ch)
                    ),
                )
            else:
                mono = pcm
            samples = _resample_linear(mono, src_sr, target_sr)

    processed = _trim_and_norm_pcm16(samples, target_sr, trim_db=trim_db, target_dbfs=target_dbfs)
    if len(processed) == 0:
        return 0.0
    if sys.byteorder != "little":
        processed.byteswap()
    with wave.open(str(dst), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(target_sr)
        wf.writeframes(processed.tobytes())
    return len(processed) / float(target_sr)


def cmd_split(args: argparse.Namespace) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise SystemExit("FFmpeg is required for `split`. Install it with: apt-get install -y ffmpeg")

    src = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    if not files:
        raise SystemExit(f"No audio files found at {src}")

    manifest_rows: list[tuple[str, str, str]] = []
    idx = 0
    for fpath in files:
        # 1. Detect silences via FFmpeg
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-i",
                str(fpath),
                "-af",
                f"silencedetect=noise={args.silence_db}dB:d={args.min_silence}",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
        )
        log = proc.stderr
        dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", log)
        total_dur = 0.0
        if dur_match:
            total_dur = (
                int(dur_match.group(1)) * 3600
                + int(dur_match.group(2)) * 60
                + float(dur_match.group(3))
            )
        starts = [float(m) for m in re.findall(r"silence_start:\s*([0-9.]+)", log)]
        ends = [float(m) for m in re.findall(r"silence_end:\s*([0-9.]+)", log)]
        silences = [(s, ends[i]) for i, s in enumerate(starts) if i < len(ends)]

        # Convert silence intervals to speech segments
        segments: list[tuple[float, float]] = []
        cursor = 0.0
        for s_start, s_end in silences:
            if s_start - cursor >= args.min_sec:
                segments.append((max(0.0, cursor - 0.05), s_start + 0.05))
            cursor = s_end
        if total_dur > 0 and total_dur - cursor >= args.min_sec:
            segments.append((max(0.0, cursor - 0.05), total_dur))

        # Split overly long speech segments cleanly at max_sec
        final_segs: list[tuple[float, float]] = []
        for seg_s, seg_e in segments:
            cur = seg_s
            while seg_e - cur > args.max_sec:
                final_segs.append((cur, cur + args.max_sec))
                cur += args.max_sec
            if seg_e - cur >= args.min_sec:
                final_segs.append((cur, seg_e))

        for seg_s, seg_e in final_segs:
            idx += 1
            clip_name = f"{safe_id(args.speaker)}_{idx:04d}.wav"
            clip_path = clips_dir / clip_name
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{seg_s:.3f}",
                    "-to",
                    f"{seg_e:.3f}",
                    "-i",
                    str(fpath),
                    "-ac",
                    "1",
                    "-ar",
                    str(TARGET_SR),
                    "-c:a",
                    "pcm_s16le",
                    str(clip_path),
                ],
                check=True,
            )
            manifest_rows.append((clip_name, safe_id(args.speaker), ""))

    csv_path = out_dir / "transcripts.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "speaker", "text"])
        w.writerows(manifest_rows)

    print(f"Split complete: {len(manifest_rows)} clips saved to {clips_dir}")
    print(f"Template transcript table: {csv_path}")
    print("Next: fill in exact Khmer text in the `text` column, then run `build`.")


def cmd_build(args: argparse.Namespace) -> None:
    audio_dir = Path(args.audio_dir).expanduser().resolve()
    transcript_path = Path(args.transcripts).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    if not audio_dir.is_dir():
        raise SystemExit(f"Audio directory not found: {audio_dir}")
    if not transcript_path.is_file():
        raise SystemExit(f"Transcript file not found: {transcript_path}")

    rows = read_transcript_rows(transcript_path, default_speaker=args.speaker)
    if not rows:
        raise SystemExit(f"No valid (file, text) rows found in {transcript_path}")

    index_map = index_audio_files(audio_dir)
    kept_rows: list[dict[str, str]] = []
    dropped: Counter[str] = Counter()
    spk_dur: Counter[str] = Counter()
    spk_cnt: Counter[str] = Counter()
    char_counts: Counter[str] = Counter()
    total_sec = 0.0

    for i, r in enumerate(rows, start=1):
        src = resolve_audio_path(audio_dir, r["file"], index_map)
        if src is None:
            dropped["missing_audio"] += 1
            continue
        text = clean_khmer_transcript(r["text"])
        if len(text) < args.min_chars:
            dropped["short_text"] += 1
            continue
        spk = safe_id(r["speaker"] or args.speaker)
        utt_id = f"{safe_id(src.stem)}_{i:04d}" if args.unique_ids else safe_id(src.stem)
        rel_path = f"data/{spk}/{utt_id}.wav"
        dst = out_dir / rel_path
        try:
            dur = convert_to_wav_22k(
                src,
                dst,
                target_sr=TARGET_SR,
                trim_db=args.trim_db,
                target_dbfs=args.target_db,
            )
        except Exception as exc:
            dropped[f"convert_error:{type(exc).__name__}"] += 1
            continue
        if dur < args.min_sec:
            if dst.exists():
                dst.unlink()
            dropped["too_short_audio"] += 1
            continue
        if dur > args.max_sec:
            if dst.exists():
                dst.unlink()
            dropped["too_long_audio"] += 1
            continue

        kept_rows.append({"file": rel_path, "speaker": spk, "text": text})
        spk_dur[spk] += dur
        spk_cnt[spk] += 1
        char_counts.update(text)
        total_sec += dur

    if not kept_rows:
        raise SystemExit(f"No clips survived filtering. Dropped: {dict(dropped)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_csv = out_dir / "metadata.csv"
    with meta_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "speaker", "text"])
        w.writeheader()
        w.writerows(kept_rows)

    report: dict[str, Any] = {
        "sample_rate": TARGET_SR,
        "kept_clips": len(kept_rows),
        "total_minutes": round(total_sec / 60.0, 2),
        "total_hours": round(total_sec / 3600.0, 3),
        "speakers": {
            s: {"clips": spk_cnt[s], "minutes": round(spk_dur[s] / 60.0, 2)}
            for s in sorted(spk_cnt)
        },
        "dropped": dict(dropped),
        "unique_chars": len(char_counts),
        "chars_preview": "".join(sorted(char_counts)),
    }
    report_path = out_dir / "dataset_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Dataset ready at: {out_dir}")
    print(f"  metadata.csv: {len(kept_rows)} clips ({total_sec / 60.0:.2f} min / {total_sec / 3600.0:.3f} h)")
    print(f"  speakers: {report['speakers']}")
    print(f"  unique chars: {report['unique_chars']}")
    if dropped:
        print(f"  dropped: {dict(dropped)}")
    if total_sec < 15 * 60:
        print("  NOTE: Under 15 minutes of audio — good for quick test, 30–60+ min recommended for natural Khmer TTS!")


def cmd_validate(args: argparse.Namespace) -> None:
    ds_dir = Path(args.dataset_dir).expanduser().resolve()
    meta_csv = ds_dir / "metadata.csv"
    if not meta_csv.is_file():
        raise SystemExit(f"metadata.csv not found in {ds_dir}")

    rows = read_transcript_rows(meta_csv, default_speaker="custom")
    total_sec = 0.0
    missing = 0
    bad_sr = 0
    char_counts: Counter[str] = Counter()
    speakers: Counter[str] = Counter()

    for r in rows:
        p = ds_dir / r["file"]
        if not p.is_file():
            missing += 1
            continue
        with wave.open(str(p), "rb") as wf:
            if wf.getframerate() != TARGET_SR or wf.getnchannels() != 1:
                bad_sr += 1
            total_sec += wf.getnframes() / float(wf.getframerate())
        speakers[r["speaker"]] += 1
        char_counts.update(clean_khmer_transcript(r["text"]))

    summary = {
        "rows": len(rows),
        "missing_files": missing,
        "non_22k_mono": bad_sr,
        "total_minutes": round(total_sec / 60.0, 2),
        "speakers": dict(speakers),
        "unique_chars": len(char_counts),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if missing or bad_sr:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Khmer custom VITS dataset tool (split / build / validate)."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("split", help="Split long audio files on silences using FFmpeg.")
    sp.add_argument("--input", required=True, help="Audio file or folder of long recordings.")
    sp.add_argument("--out", required=True, help="Output folder for clips/ + transcripts.csv.")
    sp.add_argument("--speaker", default="my_voice", help="Speaker label.")
    sp.add_argument("--silence-db", type=float, default=-38.0)
    sp.add_argument("--min-silence", type=float, default=0.35)
    sp.add_argument("--min-sec", type=float, default=1.5)
    sp.add_argument("--max-sec", type=float, default=10.0)

    bd = sub.add_parser("build", help="Convert clips + transcripts into khmer-vits metadata.csv format.")
    bd.add_argument("--audio-dir", required=True, help="Folder containing raw audio clips.")
    bd.add_argument("--transcripts", required=True, help="CSV / TSV / pipe TXT mapping file -> text.")
    bd.add_argument("--out", required=True, help="Output dataset directory for khmer-vits prepare.")
    bd.add_argument("--speaker", default="my_voice", help="Default speaker name when column omitted.")
    bd.add_argument("--min-sec", type=float, default=1.0)
    bd.add_argument("--max-sec", type=float, default=15.0)
    bd.add_argument("--min-chars", type=int, default=3)
    bd.add_argument("--trim-db", type=float, default=40.0)
    bd.add_argument("--target-db", type=float, default=-20.0)
    bd.add_argument("--unique-ids", action="store_true", help="Append row index to output clip names.")

    vd = sub.add_parser("validate", help="Validate an existing metadata.csv dataset folder.")
    vd.add_argument("--dataset-dir", required=True)

    args = ap.parse_args()
    if args.cmd == "split":
        cmd_split(args)
    elif args.cmd == "build":
        cmd_build(args)
    else:
        cmd_validate(args)


if __name__ == "__main__":
    main()
