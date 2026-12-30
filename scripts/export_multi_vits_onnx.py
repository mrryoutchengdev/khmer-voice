"""Export ``Lykheang/khmer_vits_tts_v1`` (multi-speaker 22.05 kHz VITS) to ONNX.

Trained on the Khmer ASR Cultural Dataset by Digital Divide Data (**CC-BY-SA-4.0**).
Code from ``https://github.com/LykheangPeng/Khmer_VITs_TTS`` (MIT).

Produces:
  - ``khmer_multi_v1.onnx``: Self-contained ONNX graph with inputs:
      * ``x``: ``int64[1, T]``
      * ``x_lengths``: ``int64[1]``
      * ``sid``: ``int64[1]`` (speaker ID 0..9)
      * ``scales``: ``float32[3]`` = ``[noise_scale, length_scale, noise_scale_w]``
    and output ``y``: ``float32[1, N]``.
  - ``khmer_multi_v1_meta.json``: Vocabulary list, blank/add_blank metadata,
    exact speaker IDs, default scales, and CC-BY-SA-4.0 attribution.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import traceback
import wave
from pathlib import Path
from typing import Any

SOURCE_REPO = "Lykheang/khmer_vits_tts_v1"
TEST_SENTENCE = "ប្រទេសកម្ពុជាមានប្រជាជនជាង ១៦ លាននាក់។"
MAIN_SPEAKERS = (
    "m-adt2-0002",  # M, 9.64 h
    "m-adt1-0002",  # M, 7.01 h
    "m-adt1-0003",  # M, 1.82 h
    "m-adt1-0004",  # M, 1.21 h
    "f-adt2-0002",  # F, 8.51 h
    "f-adt1-0002",  # F, 8.34 h
)


def emit_annotation(level: str, title: str, message: str) -> None:
    clean = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    if os.getenv("GITHUB_ACTIONS") == "true":
        print(f"::{level} title={title}::{clean}", flush=True)
    else:
        print(f"[{level.upper()}] {title}: {message}", flush=True)


def write_wav(path: Path, samples: Any, sample_rate: int) -> None:
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32).squeeze()
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.99:
        arr = arr * (0.95 / peak)
    pcm = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def build_and_export(
    source_repo: str,
    out_dir: Path,
    model_filename: str,
    meta_filename: str,
    opset: int,
    noise_scale: float,
    noise_scale_w: float,
    length_scale: float,
) -> dict[str, Any]:
    import khmer_vits.models.commons as kv_commons
    import khmer_vits.models.synthesizer as kv_synth
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from huggingface_hub import hf_hub_download
    from khmer_vits.inference import load_generator
    from khmer_vits.text import normalize_khmer

    def _dynamic_sequence_mask(length: Any, max_length: Any = None) -> Any:
        max_len = length.max() if max_length is None else max_length
        x_rng = torch.arange(max_len, dtype=length.dtype, device=length.device)
        return x_rng.unsqueeze(0) < length.unsqueeze(1)

    kv_commons.sequence_mask = _dynamic_sequence_mask
    kv_synth.sequence_mask = _dynamic_sequence_mask

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading G_latest.pt from {source_repo}...", flush=True)
    ckpt_path = hf_hub_download(repo_id=source_repo, filename="G_latest.pt")

    print("Loading generator on CPU (folding weight_norm)...", flush=True)
    net_g, hp, tok, speakers = load_generator(ckpt_path, device="cpu", fold_weight_norm=True)
    net_g.eval()
    net_g.to(torch.float32)

    sample_rate = int(hp["sample_rate"])
    add_blank = bool(hp["add_blank"])
    symbols = [str(s) for s in tok.symbols]
    speaker_list = [str(s) for s in speakers]

    norm_text = normalize_khmer(TEST_SENTENCE)
    sample_ids, unknown = tok.encode(norm_text, add_blank=add_blank, return_unknown=True)
    short_norm = normalize_khmer("សួស្តី!")
    short_ids = tok.encode(short_norm, add_blank=add_blank)
    print(f"Normalized: {norm_text}", flush=True)
    print(f"Encoded len={len(sample_ids)}, short_len={len(short_ids)}, unknown={unknown}", flush=True)

    # Confirm our exact speaker table
    speaker_entries = [{"id": idx, "name": name} for idx, name in enumerate(speaker_list)]
    emit_annotation(
        "notice",
        "multi_vits_meta",
        (
            f"sr={sample_rate} n_vocab={len(symbols)} add_blank={add_blank} "
            f"n_speakers={len(speaker_list)} speakers={','.join(f'{i}:{n}' for i, n in enumerate(speaker_list))}"
        ),
    )

    class MultiVitsWrapper(torch.nn.Module):
        def __init__(self, g: Any) -> None:
            super().__init__()
            self.g = g

        def forward(
            self,
            x: torch.Tensor,
            x_lengths: torch.Tensor,
            sid: torch.Tensor,
            scales: torch.Tensor,
        ) -> torch.Tensor:
            out = self.g.infer(
                x,
                x_lengths,
                sid=sid,
                noise_scale=scales[0],
                length_scale=scales[1],
                noise_scale_w=scales[2],
            )
            return out[0].reshape(1, -1)

    wrapper = MultiVitsWrapper(net_g)
    wrapper.eval()

    dummy_x = torch.tensor([sample_ids], dtype=torch.long)
    dummy_len = torch.tensor([len(sample_ids)], dtype=torch.long)
    default_sid = speaker_list.index("m-adt2-0002") if "m-adt2-0002" in speaker_list else 0
    dummy_sid = torch.tensor([default_sid], dtype=torch.long)
    dummy_scales = torch.tensor([noise_scale, length_scale, noise_scale_w], dtype=torch.float32)

    onnx_path = out_dir / model_filename
    export_kwargs: dict[str, Any] = {
        "input_names": ["x", "x_lengths", "sid", "scales"],
        "output_names": ["y"],
        "dynamic_axes": {
            "x": {1: "text_len"},
            "y": {1: "audio_len"},
        },
        "opset_version": opset,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    print(f"Exporting {onnx_path.name} (opset={opset})...", flush=True)
    torch.manual_seed(42)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_x, dummy_len, dummy_sid, dummy_scales),
            str(onnx_path),
            **export_kwargs,
        )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Exported {onnx_path.name} ({size_mb:.2f} MB)", flush=True)

    # Verify ONNX Runtime on all 6 main speakers + dynamic length + speed scale
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    def run_ort(ids_list: list[int], sid_val: int, l_scale: float) -> tuple[float, float, Any]:
        x_np = np.array([ids_list], dtype=np.int64)
        l_np = np.array([len(ids_list)], dtype=np.int64)
        s_np = np.array([sid_val], dtype=np.int64)
        sc_np = np.array([noise_scale, l_scale, noise_scale_w], dtype=np.float32)
        y_np = np.asarray(
            session.run(None, {"x": x_np, "x_lengths": l_np, "sid": s_np, "scales": sc_np})[0],
            dtype=np.float32,
        ).squeeze()
        if not np.isfinite(y_np).all():
            raise RuntimeError(f"NaN/Inf in ONNX output for sid={sid_val}")
        dur_s = float(y_np.size) / float(sample_rate)
        rms_v = float(np.sqrt(np.mean(y_np**2))) if y_np.size else 0.0
        return dur_s, rms_v, y_np

    short_dur, short_rms, _ = run_ort(short_ids, default_sid, length_scale)
    fast_dur, _, _ = run_ort(sample_ids, default_sid, 0.8)
    slow_dur, _, _ = run_ort(sample_ids, default_sid, 1.25)
    print(
        f"Dynamic checks: short={short_dur:.2f}s(rms={short_rms:.4f}) fast={fast_dur:.2f}s slow={slow_dur:.2f}s",
        flush=True,
    )
    if slow_dur <= fast_dur * 1.15:
        raise RuntimeError(f"length_scale appears frozen: fast={fast_dur:.2f}s slow={slow_dur:.2f}s")

    verify_results: list[dict[str, Any]] = []
    for spk_name in MAIN_SPEAKERS:
        if spk_name not in speaker_list:
            continue
        sid_val = speaker_list.index(spk_name)
        dur, rms, y_np = run_ort(sample_ids, sid_val, length_scale)
        if dur < 0.5 or rms < 0.005:
            raise RuntimeError(f"Suspicious output for {spk_name}: dur={dur:.2f}s rms={rms:.4f}")
        verify_results.append(
            {"speaker": spk_name, "sid": sid_val, "duration_s": round(dur, 2), "rms": round(rms, 4)}
        )
        write_wav(out_dir / f"test_{spk_name}.wav", y_np, sample_rate)
        print(f"  ORT[{spk_name} sid={sid_val}] dur={dur:.2f}s rms={rms:.4f}", flush=True)

    # Assert variable duration across speakers/sentences (catches baked max_length bugs!)
    long_min_dur = min(r["duration_s"] for r in verify_results)
    if long_min_dur <= short_dur * 1.3:
        raise RuntimeError(f"Sequence length appears frozen: short={short_dur:.2f}s long_min={long_min_dur:.2f}s")

    emit_annotation(
        "notice",
        "dynamic_checks_ok",
        f"short={short_dur:.2f}s fast(0.8)={fast_dur:.2f}s slow(1.25)={slow_dur:.2f}s",
    )

    meta = {
        "model_id": source_repo,
        "source_repo": source_repo,
        "architecture": "vits_multispeaker",
        "license": "cc-by-sa-4.0",
        "sample_rate": sample_rate,
        "add_blank": add_blank,
        "blank": symbols[0] if symbols else "_",
        "blank_id": 0,
        "unk_id": None,
        "do_lower_case": False,
        "supports_sid": True,
        "supports_scales": True,
        "default_noise_scale": noise_scale,
        "default_length_scale": length_scale,
        "default_noise_scale_w": noise_scale_w,
        "vocab": symbols,
        "speakers": speaker_entries,
    }
    meta_path = out_dir / meta_filename
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "onnx_file": model_filename,
        "onnx_size_mb": round(size_mb, 2),
        "sample_rate": sample_rate,
        "vocab_len": len(symbols),
        "add_blank": add_blank,
        "speakers": speaker_entries,
        "verify": verify_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Lykheang/khmer_vits_tts_v1 to ONNX.")
    parser.add_argument("--source-repo", default=SOURCE_REPO)
    parser.add_argument("--out-dir", default="./multi_vits_export")
    parser.add_argument("--model-filename", default="khmer_multi_v1.onnx")
    parser.add_argument("--meta-filename", default="khmer_multi_v1_meta.json")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--noise-scale", type=float, default=0.667)
    parser.add_argument("--noise-scale-w", type=float, default=0.8)
    parser.add_argument("--length-scale", type=float, default=1.0)
    parser.add_argument("--target-repo", default="mrryoutchengdev/khmer-voice-tts-small")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    try:
        report = build_and_export(
            source_repo=args.source_repo,
            out_dir=out_dir,
            model_filename=args.model_filename,
            meta_filename=args.meta_filename,
            opset=args.opset,
            noise_scale=args.noise_scale,
            noise_scale_w=args.noise_scale_w,
            length_scale=args.length_scale,
        )
    except Exception as exc:
        tb_tail = " | ".join(traceback.format_exc().strip().splitlines()[-6:])
        emit_annotation("error", "multi_vits_export_failed", f"{type(exc).__name__}: {exc} [{tb_tail}]")
        raise

    summary_str = "/".join(
        f"{r['speaker']}({r['sid']}):{r['duration_s']}s(rms={r['rms']})" for r in report["verify"]
    )
    emit_annotation(
        "notice",
        "multi_vits_export_ok",
        (
            f"file={report['onnx_file']} size={report['onnx_size_mb']}MB "
            f"sr={report['sample_rate']} vocab={report['vocab_len']} "
            f"verify={summary_str}"
        ),
    )
    (out_dir / "export_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if args.upload:
        from huggingface_hub import HfApi

        token = os.getenv("HF_TOKEN") or None
        if not token:
            emit_annotation("error", "missing_hf_token", "HF_TOKEN not set.")
            sys.exit(1)
        api = HfApi(token=token)
        api.create_repo(repo_id=args.target_repo, repo_type="model", exist_ok=True)
        for fname in (args.model_filename, args.meta_filename):
            api.upload_file(
                path_or_fileobj=str(out_dir / fname),
                path_in_repo=fname,
                repo_id=args.target_repo,
                repo_type="model",
                commit_message=f"Add {fname} exported from {args.source_repo} (CC-BY-SA-4.0)",
            )
        emit_annotation(
            "notice",
            "multi_vits_upload_ok",
            f"Uploaded {args.model_filename} & {args.meta_filename} to {args.target_repo}",
        )


if __name__ == "__main__":
    main()
