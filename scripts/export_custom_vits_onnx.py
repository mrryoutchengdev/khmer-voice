"""Export ANY custom ``khmer-vits`` checkpoint (``G_latest.pt``) to dynamic ONNX
100% compatible with the **កម្មវិធីនិទានរឿង / khmer-voice** Android APK.

Produces:
  - ``<model-filename>`` (e.g. ``custom_voice.onnx``) with dynamic inputs:
      * ``x``: ``int64[1, T]``
      * ``x_lengths``: ``int64[1]``
      * ``sid``: ``int64[1]`` (speaker ID 0..N-1)
      * ``scales``: ``float32[3]`` = ``[noise_scale, length_scale, noise_scale_w]``
    and output ``y``: ``float32[1, N]``.
  - ``<meta-filename>`` (e.g. ``custom_voice_meta.json``) containing exact
    vocabulary, blank/add_blank settings, sample rate, default scales, and speakers.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import wave
from pathlib import Path
from typing import Any

TEST_LONG = "កាលពីព្រេងនាយ នៅក្នុងភូមិដ៏ស្ងប់ស្ងាត់មួយ មានរឿងរ៉ាវដ៏អស្ចារ្យបានកើតឡើង។"
TEST_SHORT = "សួស្តី!"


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


def export_checkpoint(
    ckpt_path: Path,
    out_dir: Path,
    model_filename: str,
    meta_filename: str,
    model_id: str,
    license_id: str,
    opset: int = 17,
    noise_scale: float = 0.50,
    noise_scale_w: float = 0.60,
    length_scale: float = 1.0,
) -> dict[str, Any]:
    import khmer_vits.models.commons as kv_commons
    import khmer_vits.models.synthesizer as kv_synth
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from khmer_vits.inference import load_generator
    from khmer_vits.text import normalize_khmer

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Keep sequence_mask dynamic so ONNX does not bake a fixed audio duration.
    def _dynamic_sequence_mask(length: Any, max_length: Any = None) -> Any:
        max_len = length.max() if max_length is None else max_length
        x_rng = torch.arange(max_len, dtype=length.dtype, device=length.device)
        return x_rng.unsqueeze(0) < length.unsqueeze(1)

    kv_commons.sequence_mask = _dynamic_sequence_mask
    kv_synth.sequence_mask = _dynamic_sequence_mask

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading checkpoint: {ckpt_path}", flush=True)
    net_g, hp, tok, speakers = load_generator(str(ckpt_path), device="cpu", fold_weight_norm=True)
    net_g.eval()
    net_g.to(torch.float32)

    sample_rate = int(hp["sample_rate"])
    add_blank = bool(hp["add_blank"])
    symbols = [str(s) for s in tok.symbols]
    speaker_list = [str(s) for s in speakers]

    long_norm = normalize_khmer(TEST_LONG)
    short_norm = normalize_khmer(TEST_SHORT)
    long_ids, unknown = tok.encode(long_norm, add_blank=add_blank, return_unknown=True)
    short_ids = tok.encode(short_norm, add_blank=add_blank)
    if len(long_ids) < 3 or len(short_ids) < 3:
        raise RuntimeError(
            "Checkpoint vocabulary did not match test Khmer sentences. "
            "Check that your dataset contains standard Khmer Unicode text."
        )
    if unknown:
        print(f"Note: characters outside custom vocab ignored in smoke test: {unknown}", flush=True)

    class CustomVitsWrapper(torch.nn.Module):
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

    wrapper = CustomVitsWrapper(net_g)
    wrapper.eval()

    dummy_x = torch.tensor([long_ids], dtype=torch.long)
    dummy_len = torch.tensor([len(long_ids)], dtype=torch.long)
    dummy_sid = torch.tensor([0], dtype=torch.long)
    dummy_scales = torch.tensor([noise_scale, length_scale, noise_scale_w], dtype=torch.float32)

    onnx_path = out_dir / model_filename
    export_kwargs: dict[str, Any] = {
        "input_names": ["x", "x_lengths", "sid", "scales"],
        "output_names": ["y"],
        "dynamic_axes": {"x": {1: "text_len"}, "y": {1: "audio_len"}},
        "opset_version": opset,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.manual_seed(42)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_x, dummy_len, dummy_sid, dummy_scales),
            str(onnx_path),
            **export_kwargs,
        )

    onnx.checker.check_model(onnx.load(str(onnx_path)))
    size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Exported {onnx_path.name} ({size_mb:.2f} MB)", flush=True)

    # Verify with ONNX Runtime CPU (same backend used inside Android APK!)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    def run_ort(ids_list: list[int], sid_val: int, l_scale: float) -> tuple[float, float, Any]:
        y_np = np.asarray(
            session.run(
                None,
                {
                    "x": np.array([ids_list], dtype=np.int64),
                    "x_lengths": np.array([len(ids_list)], dtype=np.int64),
                    "sid": np.array([sid_val], dtype=np.int64),
                    "scales": np.array([noise_scale, l_scale, noise_scale_w], dtype=np.float32),
                },
            )[0],
            dtype=np.float32,
        ).squeeze()
        if not np.isfinite(y_np).all():
            raise RuntimeError(f"NaN/Inf in ONNX output for sid={sid_val}")
        dur = float(y_np.size) / float(sample_rate)
        rms = float(np.sqrt(np.mean(y_np**2))) if y_np.size else 0.0
        return dur, rms, y_np

    short_dur, short_rms, _ = run_ort(short_ids, 0, length_scale)
    fast_dur, _, _ = run_ort(long_ids, 0, 0.8)
    slow_dur, _, _ = run_ort(long_ids, 0, 1.25)
    print(
        f"Dynamic checks: short={short_dur:.2f}s (rms={short_rms:.4f}) | "
        f"fast(0.8)={fast_dur:.2f}s | slow(1.25)={slow_dur:.2f}s",
        flush=True,
    )
    if slow_dur <= fast_dur * 1.15:
        raise RuntimeError(f"length_scale appears frozen: fast={fast_dur:.2f}s slow={slow_dur:.2f}s")

    verify_speakers: list[dict[str, Any]] = []
    for idx, name in enumerate(speaker_list):
        dur, rms, wav_np = run_ort(long_ids, idx, length_scale)
        sample_wav = out_dir / f"preview_{idx}_{name}.wav"
        write_wav(sample_wav, wav_np, sample_rate)
        verify_speakers.append(
            {"id": idx, "name": name, "duration_s": round(dur, 2), "rms": round(rms, 4)}
        )
        print(f"  speaker[{idx}] {name}: {dur:.2f}s rms={rms:.4f} -> {sample_wav.name}", flush=True)

    meta = {
        "model_id": model_id,
        "architecture": "vits_multispeaker" if len(speaker_list) > 1 else "vits_singlespeaker",
        "license": license_id,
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
        "speakers": [{"id": i, "name": n} for i, n in enumerate(speaker_list)],
    }
    meta_path = out_dir / meta_filename
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "onnx_file": str(onnx_path),
        "meta_file": str(meta_path),
        "size_mb": round(size_mb, 2),
        "sample_rate": sample_rate,
        "vocab_len": len(symbols),
        "speakers": verify_speakers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a custom khmer-vits G_latest.pt checkpoint to APK-compatible ONNX."
    )
    parser.add_argument("--ckpt", required=True, help="Path to trained G_latest.pt checkpoint.")
    parser.add_argument("--out-dir", default="./custom_vits_export")
    parser.add_argument("--model-filename", default="custom_voice.onnx")
    parser.add_argument("--meta-filename", default="custom_voice_meta.json")
    parser.add_argument("--model-id", default="custom/khmer-voice-vits")
    parser.add_argument("--license", default="private")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--noise-scale", type=float, default=0.50)
    parser.add_argument("--noise-scale-w", type=float, default=0.60)
    parser.add_argument("--length-scale", type=float, default=1.0)
    parser.add_argument("--target-hf-repo", default="", help="Optional HF repo to upload to.")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    report = export_checkpoint(
        ckpt_path=Path(args.ckpt).expanduser().resolve(),
        out_dir=Path(args.out_dir).expanduser().resolve(),
        model_filename=args.model_filename,
        meta_filename=args.meta_filename,
        model_id=args.model_id,
        license_id=args.license,
        opset=args.opset,
        noise_scale=args.noise_scale,
        noise_scale_w=args.noise_scale_w,
        length_scale=args.length_scale,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.upload:
        if not args.target_hf_repo:
            raise SystemExit("Pass --target-hf-repo <username>/<repo> with --upload.")
        token = os.getenv("HF_TOKEN") or None
        if not token:
            raise SystemExit("HF_TOKEN environment variable is required for --upload.")
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=args.target_hf_repo, repo_type="model", exist_ok=True)
        out_dir = Path(args.out_dir).expanduser().resolve()
        for fname in (args.model_filename, args.meta_filename):
            api.upload_file(
                path_or_fileobj=str(out_dir / fname),
                path_in_repo=fname,
                repo_id=args.target_hf_repo,
                repo_type="model",
                commit_message=f"Upload custom Khmer VITS model {fname}",
            )
        print(f"Uploaded to https://huggingface.co/{args.target_hf_repo}")


if __name__ == "__main__":
    main()
