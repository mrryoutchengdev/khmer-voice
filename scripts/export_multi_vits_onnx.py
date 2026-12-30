"""Inspect and export ``Lykheang/khmer_vits_tts_v1`` (multi-speaker 22.05 kHz VITS) to ONNX.

CC-BY-SA-4.0 (trained on the Khmer ASR Cultural Dataset by Digital Divide Data).
Produces a single self-contained ONNX model supporting all 10 speakers (6 main recommended:
4 male + 2 female) plus ``multi_meta.json`` with vocabulary, speaker IDs, and sample rate.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import shutil
import sys
import traceback
import wave
from pathlib import Path
from typing import Any

SOURCE_REPO = "Lykheang/khmer_vits_tts_v1"
TEST_SENTENCES = [
    "សួស្តី!",
    "ប្រទេសកម្ពុជាមានប្រជាជនជាង ១៦ លាននាក់។",
    "សួស្តីអ្នកទាំងអស់គ្នា សូមស្វាគមន៍មកកាន់ប្រព័ន្ធបម្លែងអត្ថបទខ្មែរទៅជាសំឡេង។",
]


def emit_annotation(level: str, title: str, message: str) -> None:
    clean = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    if os.getenv("GITHUB_ACTIONS") == "true":
        print(f"::{level} title={title}::{clean}", flush=True)
    else:
        print(f"[{level.upper()}] {title}: {message}", flush=True)


def parse_frontmatter(readme_text: str) -> dict[str, Any]:
    match = re.match(r"^---\s*\n(.*?)\n---", readme_text, flags=re.DOTALL)
    if not match:
        return {}
    result: dict[str, Any] = {}
    current_list_key: str | None = None
    for raw_line in match.group(1).splitlines():
        line = raw_line.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.startswith("  - ") or line.startswith("- "):
            if current_list_key:
                result.setdefault(current_list_key, []).append(
                    line.split("- ", 1)[1].strip().strip('"').strip("'")
                )
            continue
        current_list_key = None
        if ":" in line:
            key, val = line.split(":", 1)
            key, val = key.strip(), val.strip().strip('"').strip("'")
            if val == "":
                current_list_key = key
                result[key] = []
            else:
                result[key] = val
    return result


def inspect_source(source_repo: str) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    info = api.model_info(source_repo)
    files = sorted(s.rfilename for s in info.siblings)

    readme_text = ""
    frontmatter: dict[str, Any] = {}
    if "README.md" in files:
        readme_path = Path(hf_hub_download(repo_id=source_repo, filename="README.md"))
        readme_text = readme_path.read_text(encoding="utf-8", errors="replace")
        frontmatter = parse_frontmatter(readme_text)

    # Extract GitHub URLs and code snippet hints from README
    gh_urls = sorted(set(re.findall(r"https://github\.com/[^\s)\]`\"'>]+", readme_text)))
    usage_match = re.search(r"##\s*[^\n]*Usage[^\n]*\n(.*?)(?=\n##\s|\Z)", readme_text, flags=re.DOTALL | re.I)
    usage_excerpt = usage_match.group(1).strip()[:1200] if usage_match else readme_text[:1200]

    json_previews: dict[str, Any] = {}
    for f in files:
        if f.endswith(".json") and not f.startswith("."):
            try:
                p = Path(hf_hub_download(repo_id=source_repo, filename=f))
                if p.stat().st_size < 100_000:
                    json_previews[f] = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            except Exception as exc:
                json_previews[f] = f"<error: {exc}>"

    return {
        "source_repo": source_repo,
        "files": files,
        "license": frontmatter.get("license", "cc-by-sa-4.0"),
        "github_urls": gh_urls,
        "usage_excerpt": usage_excerpt,
        "json_previews": json_previews,
    }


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


def inspect_python_helpers(out_dir: Path, source_files: list[str], source_repo: str) -> list[str]:
    """Download lightweight .py/.json files into staging dir for inspection/import."""
    from huggingface_hub import hf_hub_download

    downloaded: list[str] = []
    for f in source_files:
        if f.endswith((".py", ".json", ".yaml", ".yml", ".txt", ".md")):
            try:
                p = Path(hf_hub_download(repo_id=source_repo, filename=f))
                if p.stat().st_size < 2_000_000:
                    dest = out_dir / "source_files" / f
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dest)
                    downloaded.append(f)
            except Exception as exc:
                print(f"Skipping {f}: {exc}", flush=True)
    return downloaded


def strip_weight_norm(module: Any) -> int:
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


def build_and_export(
    source_repo: str,
    code_dir: Path | None,
    out_dir: Path,
    model_filename: str,
    meta_filename: str,
    opset: int,
    noise_scale: float,
    noise_scale_w: float,
    length_scale: float,
    source_info: dict[str, Any],
) -> dict[str, Any]:
    """Load Lykheang VITS generator and export to ONNX with dynamic (x, x_lengths, sid, scales)."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from huggingface_hub import hf_hub_download

    if code_dir is not None and code_dir.is_dir():
        sys.path.insert(0, str(code_dir))

    # Locate checkpoint in HF repo
    ckpt_candidates = [f for f in source_info["files"] if f.endswith((".pt", ".pth"))]
    if not ckpt_candidates:
        raise FileNotFoundError(f"No .pt/.pth checkpoint found in {source_repo}: {source_info['files']}")
    ckpt_name = "G_latest.pt" if "G_latest.pt" in ckpt_candidates else ckpt_candidates[0]
    print(f"Downloading checkpoint {ckpt_name} from {source_repo}...", flush=True)
    ckpt_path = hf_hub_download(repo_id=source_repo, filename=ckpt_name)

    # Attempt to import repo's inference loader (discovered during --inspect-only)
    net_g = None
    hp = None
    tok = None
    speakers = None
    import importlib

    for mod_name in ("infer", "inference", "khmer_vits.infer", "src.infer"):
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "load_generator"):
                net_g, hp, tok, speakers = mod.load_generator(ckpt_path)
                emit_annotation("notice", "loader_found", f"Loaded via {mod_name}.load_generator")
                break
        except Exception:
            continue

    if net_g is None:
        # Fallback: inspect checkpoint keys cleanly so we can write an exact adapter
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        keys = list(ckpt.keys()) if isinstance(ckpt, dict) else [type(ckpt).__name__]
        extra_info = {}
        if isinstance(ckpt, dict):
            for k in ("speakers", "speaker_map", "spk2id", "symbols", "vocab", "hp", "hps", "config", "iteration", "step"):
                if k in ckpt:
                    v = ckpt[k]
                    extra_info[k] = v if isinstance(v, (int, float, str, list, dict)) else str(type(v))
        msg = f"ckpt={ckpt_name} keys={keys} extra={json.dumps(extra_info, ensure_ascii=False)[:600]}"
        emit_annotation("error", "no_loader_module", msg)
        raise RuntimeError(f"Could not find load_generator(); {msg}")

    net_g.eval()
    net_g.to(torch.float32)

    # Log infer signature and speaker list
    infer_sig = str(inspect.signature(net_g.infer))
    emit_annotation(
        "notice",
        "model_loaded",
        f"infer_sig={infer_sig} speakers={speakers} hp_sr={getattr(hp, 'sampling_rate', getattr(hp, 'sample_rate', None))}",
    )

    sample_rate = int(getattr(hp, "sampling_rate", getattr(hp, "sample_rate", 22050)))

    # Extract vocabulary list + blank/add_blank metadata
    vocab_list: list[str] = []
    if hasattr(tok, "symbols"):
        vocab_list = [str(s) for s in tok.symbols]
    elif hasattr(tok, "id_to_symbol"):
        vocab_list = [str(tok.id_to_symbol[i]) for i in range(len(tok.id_to_symbol))]
    elif hasattr(tok, "char_to_id"):
        inv = {int(v): str(k) for k, v in tok.char_to_id.items()}
        vocab_list = [inv.get(i, "") for i in range(max(inv) + 1)]
    elif hasattr(tok, "stoi"):
        inv = {int(v): str(k) for k, v in tok.stoi.items()}
        vocab_list = [inv.get(i, "") for i in range(max(inv) + 1)]

    # Normalize speakers to ordered list of {"id": int, "name": str}
    speaker_entries: list[dict[str, Any]] = []
    if isinstance(speakers, dict):
        for name, sid in sorted(speakers.items(), key=lambda kv: int(kv[1])):
            speaker_entries.append({"id": int(sid), "name": str(name)})
    elif isinstance(speakers, (list, tuple)):
        for idx, name in enumerate(speakers):
            speaker_entries.append({"id": idx, "name": str(name)})

    # Encode sample sentence using repo tokenizer if available
    def encode_text(text: str) -> list[int]:
        for meth in ("encode", "text_to_ids", "tokenize"):
            if hasattr(tok, meth):
                res = getattr(tok, meth)(text)
                if hasattr(res, "tolist"):
                    res = res.tolist()
                if isinstance(res, (list, tuple)):
                    return [int(v) for v in res]
        if callable(tok):
            res = tok(text)
            if hasattr(res, "tolist"):
                res = res.tolist()
            if isinstance(res, (list, tuple)):
                return [int(v) for v in res]
        raise RuntimeError(f"Unsupported tokenizer methods on {type(tok)}: {dir(tok)}")

    sample_ids = encode_text(TEST_SENTENCES[1])
    # Check whether blank (0) is interleaved
    add_blank = bool(getattr(hp, "add_blank", len(sample_ids) >= 3 and all(sample_ids[i] == 0 for i in range(0, len(sample_ids), 2))))
    blank_id = int(getattr(tok, "pad_id", getattr(tok, "blank_id", 0)))
    blank_sym = vocab_list[blank_id] if 0 <= blank_id < len(vocab_list) else "_"

    # Strip weight_norm before export
    removed_wn = strip_weight_norm(net_g)
    print(f"Removed weight_norm from {removed_wn} layers.", flush=True)

    # Wrap VITS net_g.infer() with standard Android ONNX interface:
    #   inputs:  x (int64[1, T]), x_lengths (int64[1]), sid (int64[1]), scales (float32[3])
    #            where scales = [noise_scale, length_scale, noise_scale_w]
    #   outputs: y (float32[1, N])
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
            noise_s = scales[0]
            len_s = scales[1]
            noise_w = scales[2]
            out = self.g.infer(
                x,
                x_lengths,
                sid=sid,
                noise_scale=noise_s,
                length_scale=len_s,
                noise_scale_w=noise_w,
            )
            wav = out[0] if isinstance(out, (tuple, list)) else out
            return wav.reshape(1, -1)

    wrapper = MultiVitsWrapper(net_g)
    wrapper.eval()

    dummy_x = torch.tensor([sample_ids], dtype=torch.long)
    dummy_len = torch.tensor([len(sample_ids)], dtype=torch.long)
    default_sid = speaker_entries[0]["id"] if speaker_entries else 0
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

    # Verify ONNX Runtime on multiple speakers + sentences
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    verify_results: list[dict[str, Any]] = []
    for spk in speaker_entries[:6]:
        ids = encode_text(TEST_SENTENCES[1])
        x_np = np.array([ids], dtype=np.int64)
        l_np = np.array([len(ids)], dtype=np.int64)
        s_np = np.array([spk["id"]], dtype=np.int64)
        sc_np = np.array([noise_scale, length_scale, noise_scale_w], dtype=np.float32)
        y_np = np.asarray(
            session.run(None, {"x": x_np, "x_lengths": l_np, "sid": s_np, "scales": sc_np})[0],
            dtype=np.float32,
        ).squeeze()
        if not np.isfinite(y_np).all():
            raise RuntimeError(f"NaN/Inf for speaker {spk}")
        dur = float(y_np.size) / float(sample_rate)
        rms = float(np.sqrt(np.mean(y_np**2))) if y_np.size else 0.0
        verify_results.append({"speaker": spk["name"], "sid": spk["id"], "duration_s": round(dur, 2), "rms": round(rms, 4)})
        write_wav(out_dir / f"test_{spk['name']}.wav", y_np, sample_rate)

    meta = {
        "model_id": source_repo,
        "source_repo": source_repo,
        "architecture": "vits_multispeaker",
        "license": "cc-by-sa-4.0",
        "sample_rate": sample_rate,
        "add_blank": add_blank,
        "blank": blank_sym,
        "blank_id": blank_id,
        "unk_id": None,
        "do_lower_case": False,
        "supports_sid": True,
        "supports_scales": True,
        "default_noise_scale": noise_scale,
        "default_length_scale": length_scale,
        "default_noise_scale_w": noise_scale_w,
        "vocab": vocab_list,
        "speakers": speaker_entries,
    }
    meta_path = out_dir / meta_filename
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "onnx_file": model_filename,
        "onnx_size_mb": round(size_mb, 2),
        "sample_rate": sample_rate,
        "vocab_len": len(vocab_list),
        "add_blank": add_blank,
        "blank_id": blank_id,
        "speakers": speaker_entries,
        "verify": verify_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect/export Lykheang/khmer_vits_tts_v1 to ONNX.")
    parser.add_argument("--source-repo", default=SOURCE_REPO)
    parser.add_argument("--code-dir", default="", help="Optional local clone directory with infer.py.")
    parser.add_argument("--out-dir", default="./multi_vits_export")
    parser.add_argument("--model-filename", default="khmer_multi_v1.onnx")
    parser.add_argument("--meta-filename", default="khmer_multi_v1_meta.json")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--noise-scale", type=float, default=0.667)
    parser.add_argument("--noise-scale-w", type=float, default=0.8)
    parser.add_argument("--length-scale", type=float, default=1.0)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--target-repo", default="mrryoutchengdev/khmer-voice-tts-small")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    info = inspect_source(args.source_repo)
    downloaded_helpers = inspect_python_helpers(out_dir, info["files"], args.source_repo)
    info["downloaded_helpers"] = downloaded_helpers
    (out_dir / "source_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== Source Inspection ===")
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)

    emit_annotation(
        "notice",
        "multi_vits_inspect",
        (
            f"files={','.join(info['files'])} license={info['license']} "
            f"github={','.join(info['github_urls'])}"
        ),
    )
    emit_annotation("notice", "multi_vits_usage", info["usage_excerpt"][:700])

    if args.inspect_only:
        return

    code_dir = Path(args.code_dir).expanduser().resolve() if args.code_dir else (out_dir / "source_files")
    try:
        report = build_and_export(
            source_repo=args.source_repo,
            code_dir=code_dir,
            out_dir=out_dir,
            model_filename=args.model_filename,
            meta_filename=args.meta_filename,
            opset=args.opset,
            noise_scale=args.noise_scale,
            noise_scale_w=args.noise_scale_w,
            length_scale=args.length_scale,
            source_info=info,
        )
    except Exception as exc:
        tb_tail = " | ".join(traceback.format_exc().strip().splitlines()[-5:])
        emit_annotation("error", "multi_vits_export_failed", f"{type(exc).__name__}: {exc} [{tb_tail}]")
        raise

    summary_str = "/".join(f"{r['speaker']}({r['sid']}):{r['duration_s']}s(rms={r['rms']})" for r in report["verify"])
    emit_annotation(
        "notice",
        "multi_vits_export_ok",
        (
            f"file={report['onnx_file']} size={report['onnx_size_mb']}MB "
            f"sr={report['sample_rate']} vocab={report['vocab_len']} "
            f"add_blank={report['add_blank']} blank_id={report['blank_id']} "
            f"n_spk={len(report['speakers'])} verify={summary_str}"
        ),
    )
    (out_dir / "export_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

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
        emit_annotation("notice", "multi_vits_upload_ok", f"Uploaded {args.model_filename} & {args.meta_filename} to {args.target_repo}")


if __name__ == "__main__":
    main()
