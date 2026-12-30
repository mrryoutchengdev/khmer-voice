"""Export ``sengtha/khmer-tts-male-v2`` (Transformers VITS) to ONNX for on-device Android TTS.

Produces:
  - ``male.onnx``: Self-contained single-file ONNX graph accepting
    ``x: int64[1, T]`` and ``x_lengths: int64[1]`` and returning ``y: float32[1, N]``.
  - ``male_meta.json``: Vocabulary list, blank symbol, sample rate, tokenizer flags,
    and source attribution metadata compatible with ``OfflineKhmerTts.kt``.
  - ``export_report.json``: Inspection + PyTorch-vs-ONNX Runtime verification summary.

Usage:
    python scripts/export_male_onnx.py --inspect-only
    python scripts/export_male_onnx.py --out-dir ./male_export
    python scripts/export_male_onnx.py --target-repo mrryoutchengdev/khmer-voice-tts-small --upload
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import wave
from pathlib import Path
from typing import Any

SOURCE_REPO = "sengtha/khmer-tts-male-v2"
TEST_SENTENCES = [
    "សួស្តី!",
    "សួស្តីអ្នកទាំងអស់គ្នា សូមស្វាគមន៍មកកាន់ប្រព័ន្ធបម្លែងអត្ថបទខ្មែរទៅជាសំឡេង។",
    "ថ្ងៃនេះអាកាសធាតុល្អណាស់នៅទីក្រុងភ្នំពេញ។",
]


def emit_annotation(level: str, title: str, message: str) -> None:
    """Emit a GitHub Actions workflow annotation when running in CI."""
    clean = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    if os.getenv("GITHUB_ACTIONS") == "true":
        print(f"::{level} title={title}::{clean}", flush=True)
    else:
        print(f"[{level.upper()}] {title}: {message}", flush=True)


def parse_frontmatter(readme_text: str) -> dict[str, Any]:
    """Extract simple YAML frontmatter keys (license, base_model, tags) without PyYAML."""
    match = re.match(r"^---\s*\n(.*?)\n---", readme_text, flags=re.DOTALL)
    if not match:
        return {}
    block = match.group(1)
    result: dict[str, Any] = {}
    current_list_key: str | None = None
    for raw_line in block.splitlines():
        line = raw_line.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.startswith("  - ") or line.startswith("- "):
            if current_list_key:
                val = line.split("- ", 1)[1].strip().strip('"').strip("'")
                result.setdefault(current_list_key, []).append(val)
            continue
        current_list_key = None
        if ":" in line:
            key, val = line.split(":", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if val == "":
                current_list_key = key
                result[key] = []
            else:
                result[key] = val
    return result


def inspect_repo(source_repo: str) -> dict[str, Any]:
    """Inspect Hugging Face repo files, license metadata, and config JSONs."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    info = api.model_info(source_repo)
    files = sorted(s.rfilename for s in info.siblings)

    frontmatter: dict[str, Any] = {}
    readme_excerpt = ""
    if "README.md" in files:
        readme_path = Path(hf_hub_download(repo_id=source_repo, filename="README.md"))
        readme_text = readme_path.read_text(encoding="utf-8", errors="replace")
        frontmatter = parse_frontmatter(readme_text)
        readme_excerpt = readme_text[:1200]

    config: dict[str, Any] = {}
    if "config.json" in files:
        cfg_path = Path(hf_hub_download(repo_id=source_repo, filename="config.json"))
        config = json.loads(cfg_path.read_text(encoding="utf-8"))

    tok_config: dict[str, Any] = {}
    if "tokenizer_config.json" in files:
        tc_path = Path(hf_hub_download(repo_id=source_repo, filename="tokenizer_config.json"))
        tok_config = json.loads(tc_path.read_text(encoding="utf-8"))

    vocab_size = None
    vocab_sample: list[str] = []
    if "vocab.json" in files:
        v_path = Path(hf_hub_download(repo_id=source_repo, filename="vocab.json"))
        vocab_dict = json.loads(v_path.read_text(encoding="utf-8"))
        vocab_size = len(vocab_dict)
        vocab_sample = list(vocab_dict.keys())[:20]

    license_val = frontmatter.get("license") or getattr(info, "card_data", None) and getattr(
        info.card_data, "license", None
    )
    if isinstance(license_val, list):
        license_str = ",".join(str(x) for x in license_val)
    else:
        license_str = str(license_val or "unknown")

    summary = {
        "source_repo": source_repo,
        "files": files,
        "license": license_str,
        "base_model": frontmatter.get("base_model"),
        "datasets": frontmatter.get("datasets"),
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures"),
        "sampling_rate": config.get("sampling_rate"),
        "num_speakers": config.get("num_speakers"),
        "vocab_size": config.get("vocab_size") or vocab_size,
        "use_stochastic_duration_prediction": config.get("use_stochastic_duration_prediction"),
        "speaking_rate": config.get("speaking_rate"),
        "noise_scale": config.get("noise_scale"),
        "noise_scale_duration": config.get("noise_scale_duration"),
        "tokenizer_class": tok_config.get("tokenizer_class"),
        "pad_token": tok_config.get("pad_token"),
        "unk_token": tok_config.get("unk_token"),
        "add_blank": tok_config.get("add_blank"),
        "do_lower_case": tok_config.get("do_lower_case"),
        "is_uroman": tok_config.get("is_uroman"),
        "vocab_sample": vocab_sample,
        "readme_excerpt": readme_excerpt,
    }
    return summary


def write_wav(path: Path, samples: Any, sample_rate: int) -> None:
    """Write a mono float32 waveform in [-1, 1] as 16-bit PCM WAV."""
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


def build_vocab_list(tokenizer: Any) -> tuple[list[str], str, int, int | None]:
    """Build an ID-indexed vocab list plus blank/pad and unk token metadata."""
    raw_vocab: dict[str, int] = tokenizer.get_vocab()
    max_id = max(raw_vocab.values())
    vocab_list = [""] * (max_id + 1)
    for token, idx in raw_vocab.items():
        if 0 <= idx < len(vocab_list):
            vocab_list[idx] = token

    pad_token = tokenizer.pad_token
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        if "<pad>" in raw_vocab:
            pad_token = "<pad>"
            pad_id = raw_vocab["<pad>"]
        elif "@" in raw_vocab:
            pad_token = "@"
            pad_id = raw_vocab["@"]
        else:
            pad_id = 0
            pad_token = vocab_list[0] or "<pad>"
    if pad_token is None:
        pad_token = vocab_list[pad_id] or "<pad>"

    unk_id = tokenizer.unk_token_id
    return vocab_list, str(pad_token), int(pad_id), (int(unk_id) if unk_id is not None else None)


def encode_with_meta(text: str, meta: dict[str, Any]) -> list[int]:
    """Replicate Android OfflineKhmerTts.kt tokenization using exported metadata."""
    id_of = {ch: i for i, ch in enumerate(meta["vocab"]) if ch != ""}
    blank_id = int(meta["blank_id"])
    unk_id = meta.get("unk_id")
    norm = text.strip()
    if meta.get("do_lower_case"):
        norm = norm.lower()
    raw_ids: list[int] = []
    for ch in norm:
        if ch in id_of:
            raw_ids.append(id_of[ch])
        elif unk_id is not None:
            raw_ids.append(int(unk_id))
    if not raw_ids:
        raise ValueError(f"No supported tokens found for text: {text!r}")
    if not meta.get("add_blank", True):
        return raw_ids
    out = [blank_id]
    for idx in raw_ids:
        out.extend([idx, blank_id])
    return out


def strip_weight_norm(module: Any) -> int:
    """Remove PyTorch weight_norm hooks so ONNX export produces clean convolutions."""
    import torch

    removed = 0
    for sub in module.modules():
        if hasattr(sub, "remove_weight_norm"):
            try:
                sub.remove_weight_norm()
                removed += 1
            except Exception:
                pass
        else:
            try:
                torch.nn.utils.remove_weight_norm(sub)
                removed += 1
            except Exception:
                pass
    return removed


def build_vits_wrapper(model: Any) -> Any:
    """Wrap Transformers VitsModel to match Android ONNX signature (x, x_lengths) -> y."""
    import torch

    class VitsOnnxWrapper(torch.nn.Module):
        def __init__(self, vits_model: Any) -> None:
            super().__init__()
            self.vits = vits_model

        def forward(self, x: torch.Tensor, x_lengths: torch.Tensor) -> torch.Tensor:
            seq_range = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
            attention_mask = (seq_range < x_lengths.unsqueeze(1)).to(torch.long)
            outputs = self.vits(
                input_ids=x,
                attention_mask=attention_mask,
                return_dict=False,
            )
            waveform = outputs[0]
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
            return waveform

    return VitsOnnxWrapper(model)


def export_model(
    source_repo: str,
    out_dir: Path,
    model_filename: str,
    meta_filename: str,
    opset: int,
    deterministic_duration: bool,
    info_summary: dict[str, Any],
) -> dict[str, Any]:
    """Load PyTorch VITS model, export to ONNX, write metadata, and verify outputs."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from transformers import AutoModelForTextToWaveform, AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer & model from {source_repo}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(source_repo)
    model = AutoModelForTextToWaveform.from_pretrained(source_repo)
    model.eval()
    model.to(torch.float32)

    if deterministic_duration and hasattr(model.config, "noise_scale_duration"):
        model.config.noise_scale_duration = 0.0
    if hasattr(model, "noise_scale_duration") and deterministic_duration:
        model.noise_scale_duration = 0.0

    sample_tok_ids = tokenizer(TEST_SENTENCES[1], return_tensors="pt")["input_ids"][0].tolist()
    vocab_list, blank_sym, blank_id, unk_id = build_vocab_list(tokenizer)
    add_blank = bool(getattr(tokenizer, "add_blank", True))
    if not hasattr(tokenizer, "add_blank") and len(sample_tok_ids) >= 3:
        # Infer blank interleaving by checking whether every even slot is pad_id.
        evens = sample_tok_ids[0::2]
        add_blank = all(tid == blank_id for tid in evens)

    num_emb = int(model.text_encoder.embed_tokens.num_embeddings)
    max_tok_id = max(sample_tok_ids) if sample_tok_ids else -1
    min_tok_id = min(sample_tok_ids) if sample_tok_ids else -1
    emit_annotation(
        "notice",
        "vocab_and_emb_debug",
        (
            f"num_emb={num_emb} cfg_vocab={getattr(model.config, 'vocab_size', None)} "
            f"tok_vocab_len={len(vocab_list)} pad={tokenizer.pad_token!r}({tokenizer.pad_token_id}) "
            f"unk={tokenizer.unk_token!r}({tokenizer.unk_token_id}) "
            f"add_blank={add_blank} hf_tok_minmax=({min_tok_id},{max_tok_id}) "
            f"hf_first12={sample_tok_ids[:12]}"
        ),
    )
    if info_summary.get("readme_excerpt"):
        emit_annotation(
            "notice",
            "readme_excerpt",
            info_summary["readme_excerpt"][:500],
        )

    # Check whether unknown/special token IDs exceed the model embedding table.
    raw_vocab = tokenizer.get_vocab()
    out_of_range = {k: v for k, v in raw_vocab.items() if v >= num_emb or v < 0}
    if out_of_range:
        emit_annotation("warning", "vocab_overflow", f"Tokens outside [0,{num_emb}): {out_of_range}")
    vocab_list = vocab_list[:num_emb]
    if blank_id >= num_emb or blank_id < 0:
        blank_id = 0
        blank_sym = vocab_list[0] if vocab_list else ""
    if unk_id is not None and (unk_id >= num_emb or unk_id < 0):
        print(f"Warning: unk_id={unk_id} >= num_emb={num_emb}; dropping unknown tokens instead.", flush=True)
        unk_id = None

    sample_rate = int(getattr(model.config, "sampling_rate", 16000))
    meta: dict[str, Any] = {
        "model_id": source_repo,
        "source_repo": source_repo,
        "architecture": type(model).__name__,
        "model_type": getattr(model.config, "model_type", "vits"),
        "sample_rate": sample_rate,
        "add_blank": add_blank,
        "blank": blank_sym,
        "blank_id": blank_id,
        "unk_id": unk_id,
        "do_lower_case": bool(getattr(tokenizer, "do_lower_case", False)),
        "is_uroman": bool(getattr(tokenizer, "is_uroman", False)),
        "license": info_summary.get("license", "unknown"),
        "num_embeddings": num_emb,
        "vocab": vocab_list,
    }

    meta_path = out_dir / meta_filename
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Sanity check encode_with_meta against HF tokenizer (clamped)
    meta_ids = encode_with_meta(TEST_SENTENCES[1], meta)
    clamped_hf_ids = [tid for tid in sample_tok_ids if 0 <= tid < num_emb]
    tok_match = meta_ids == clamped_hf_ids
    print(
        f"Tokenizer check: len(hf)={len(sample_tok_ids)}, len(meta)={len(meta_ids)}, exact_match={tok_match}",
        flush=True,
    )
    if not tok_match:
        print(f"  HF   first 20: {sample_tok_ids[:20]}", flush=True)
        print(f"  Meta first 20: {meta_ids[:20]}", flush=True)

    # Run PyTorch reference forward passes before stripping weight_norm
    torch.manual_seed(42)
    pt_stats: list[dict[str, Any]] = []
    with torch.no_grad():
        for i, sent in enumerate(TEST_SENTENCES):
            ids_list = encode_with_meta(sent, meta)
            x_t = torch.tensor([ids_list], dtype=torch.long)
            mask_t = torch.ones_like(x_t)
            wav_t = model(input_ids=x_t, attention_mask=mask_t).waveform.squeeze().cpu().numpy()
            dur = float(wav_t.size) / float(sample_rate)
            rms = float(np.sqrt(np.mean(wav_t**2))) if wav_t.size else 0.0
            peak = float(np.max(np.abs(wav_t))) if wav_t.size else 0.0
            pt_stats.append(
                {
                    "idx": i,
                    "n_tokens": len(ids_list),
                    "duration_s": round(dur, 3),
                    "rms": round(rms, 4),
                    "peak": round(peak, 4),
                }
            )
            print(f"  PyTorch[{i}] tokens={len(ids_list)} dur={dur:.2f}s rms={rms:.4f} peak={peak:.4f}", flush=True)

    removed_wn = strip_weight_norm(model)
    print(f"Removed weight_norm from {removed_wn} layers.", flush=True)

    wrapper = build_vits_wrapper(model)
    wrapper.eval()

    dummy_ids = encode_with_meta(TEST_SENTENCES[1], meta)
    dummy_x = torch.tensor([dummy_ids], dtype=torch.long)
    dummy_len = torch.tensor([len(dummy_ids)], dtype=torch.long)

    onnx_path = out_dir / model_filename
    print(f"Exporting ONNX (opset={opset}) to {onnx_path}...", flush=True)
    export_kwargs: dict[str, Any] = {
        "input_names": ["x", "x_lengths"],
        "output_names": ["y"],
        "dynamic_axes": {
            "x": {1: "text_len"},
            "y": {1: "audio_len"},
        },
        "opset_version": opset,
        "do_constant_folding": True,
    }
    # Force legacy TorchScript exporter on PyTorch 2.5+ for stable VITS dynamic axes.
    import inspect

    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.manual_seed(42)
    with torch.no_grad():
        torch.onnx.export(wrapper, (dummy_x, dummy_len), str(onnx_path), **export_kwargs)

    print("Checking ONNX graph...", flush=True)
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Exported {onnx_path.name} ({size_mb:.2f} MB)", flush=True)

    # Verify with ONNX Runtime on all 3 Khmer sentences (short, medium, long)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_stats: list[dict[str, Any]] = []
    for i, sent in enumerate(TEST_SENTENCES):
        ids_list = encode_with_meta(sent, meta)
        x_np = np.array([ids_list], dtype=np.int64)
        len_np = np.array([len(ids_list)], dtype=np.int64)
        y_np = np.asarray(session.run(None, {"x": x_np, "x_lengths": len_np})[0], dtype=np.float32).squeeze()
        if not np.isfinite(y_np).all():
            raise RuntimeError(f"ONNX output contains NaN/Inf on sentence {i}!")
        dur = float(y_np.size) / float(sample_rate)
        rms = float(np.sqrt(np.mean(y_np**2))) if y_np.size else 0.0
        peak = float(np.max(np.abs(y_np))) if y_np.size else 0.0
        if dur < 0.2 or rms < 0.002:
            raise RuntimeError(f"ONNX output looks silent/corrupt on sentence {i}: dur={dur:.3f}s rms={rms:.5f}")
        ort_stats.append(
            {
                "idx": i,
                "n_tokens": len(ids_list),
                "duration_s": round(dur, 3),
                "rms": round(rms, 4),
                "peak": round(peak, 4),
            }
        )
        write_wav(out_dir / f"test_male_{i}.wav", y_np, sample_rate)
        print(f"  ONNX[{i}]    tokens={len(ids_list)} dur={dur:.2f}s rms={rms:.4f} peak={peak:.4f}", flush=True)

    report = {
        "source": info_summary,
        "meta_summary": {
            "architecture": meta["architecture"],
            "model_type": meta["model_type"],
            "sample_rate": sample_rate,
            "add_blank": add_blank,
            "blank": blank_sym,
            "blank_id": blank_id,
            "unk_id": unk_id,
            "vocab_len": len(vocab_list),
            "do_lower_case": meta["do_lower_case"],
            "is_uroman": meta["is_uroman"],
            "tokenizer_exact_match": tok_match,
        },
        "onnx_file": model_filename,
        "onnx_size_mb": round(size_mb, 2),
        "opset": opset,
        "removed_weight_norm": removed_wn,
        "pytorch_verify": pt_stats,
        "onnx_verify": ort_stats,
        "inputs": [{"name": inp.name, "shape": inp.shape, "type": inp.type} for inp in session.get_inputs()],
        "outputs": [{"name": out.name, "shape": out.shape, "type": out.type} for out in session.get_outputs()],
    }
    (out_dir / "export_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def license_allows_same_repo(src_license: str) -> bool:
    """Only auto-upload into the CC-BY-SA-4.0 repo when source license isn't NC/unknown-conflict."""
    low = src_license.lower().strip()
    if "nc" in low:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Export sengtha/khmer-tts-male-v2 to ONNX.")
    parser.add_argument("--source-repo", default=SOURCE_REPO, help="Source HF repo ID.")
    parser.add_argument("--out-dir", default="./male_export", help="Output staging directory.")
    parser.add_argument("--model-filename", default="male.onnx", help="Output ONNX filename.")
    parser.add_argument("--meta-filename", default="male_meta.json", help="Output metadata filename.")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    parser.add_argument(
        "--deterministic-duration",
        action="store_true",
        help="Set noise_scale_duration=0.0 before export for fully deterministic lengths.",
    )
    parser.add_argument("--inspect-only", action="store_true", help="Inspect HF repo metadata only.")
    parser.add_argument("--target-repo", default="mrryoutchengdev/khmer-voice-tts-small", help="Target HF repo.")
    parser.add_argument("--upload", action="store_true", help="Upload male.onnx + male_meta.json to target repo.")
    parser.add_argument(
        "--allow-mixed-license",
        action="store_true",
        help="Upload even if detected license is NonCommercial (use only on a dedicated matching repo).",
    )
    args = parser.parse_args()

    summary = inspect_repo(args.source_repo)
    print("=== Source Repo Inspection ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    emit_annotation(
        "notice",
        "source_inspection",
        (
            f"repo={summary['source_repo']} license={summary['license']} "
            f"base_model={summary['base_model']} model_type={summary['model_type']} "
            f"sr={summary['sampling_rate']} vocab={summary['vocab_size']} "
            f"add_blank={summary['add_blank']} pad={summary['pad_token']} "
            f"stochastic_dp={summary['use_stochastic_duration_prediction']} "
            f"files={','.join(summary['files'])}"
        ),
    )

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "source_info.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if args.inspect_only:
        return

    try:
        report = export_model(
            source_repo=args.source_repo,
            out_dir=out_dir,
            model_filename=args.model_filename,
            meta_filename=args.meta_filename,
            opset=args.opset,
            deterministic_duration=args.deterministic_duration,
            info_summary=summary,
        )
    except Exception as exc:
        import traceback

        tb_tail = " | ".join(traceback.format_exc().strip().splitlines()[-4:])
        emit_annotation("error", "export_failed", f"{type(exc).__name__}: {exc} [{tb_tail}]")
        raise

    ort_durs = "/".join(f"{r['duration_s']}s(rms={r['rms']})" for r in report["onnx_verify"])
    emit_annotation(
        "notice",
        "onnx_export_ok",
        (
            f"file={report['onnx_file']} size={report['onnx_size_mb']}MB "
            f"sr={report['meta_summary']['sample_rate']} "
            f"vocab={report['meta_summary']['vocab_len']} "
            f"add_blank={report['meta_summary']['add_blank']} "
            f"blank={report['meta_summary']['blank']}({report['meta_summary']['blank_id']}) "
            f"tok_match={report['meta_summary']['tokenizer_exact_match']} "
            f"ort={ort_durs}"
        ),
    )

    if args.upload:
        src_lic = str(summary.get("license") or "unknown")
        if (
            args.target_repo == "mrryoutchengdev/khmer-voice-tts-small"
            and not args.allow_mixed_license
            and not license_allows_same_repo(src_lic)
        ):
            msg = (
                f"Skipped upload to {args.target_repo}: source license '{src_lic}' appears NonCommercial "
                f"while {args.target_repo} is CC-BY-SA-4.0. Re-run with a dedicated repo."
            )
            emit_annotation("warning", "license_guard", msg)
            sys.exit(0)

        from huggingface_hub import HfApi

        token = os.getenv("HF_TOKEN") or None
        if not token:
            emit_annotation("error", "missing_hf_token", "HF_TOKEN is not set; cannot upload.")
            sys.exit(1)

        api = HfApi(token=token)
        api.create_repo(repo_id=args.target_repo, repo_type="model", exist_ok=True)
        for fname in (args.model_filename, args.meta_filename):
            fpath = out_dir / fname
            print(f"Uploading {fname} -> https://huggingface.co/{args.target_repo} ...", flush=True)
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=fname,
                repo_id=args.target_repo,
                repo_type="model",
                commit_message=f"Add {fname} exported from {args.source_repo} ({src_lic})",
            )
        emit_annotation(
            "notice",
            "hf_upload_ok",
            f"Uploaded {args.model_filename} & {args.meta_filename} to {args.target_repo} (license={src_lic})",
        )


if __name__ == "__main__":
    main()
