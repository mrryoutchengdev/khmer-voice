"""Repackage / mirror ``sengtha/khmer-tts-female-v2`` ONNX files into a new Hugging Face model repo.

Preserves required CC-BY-SA-4.0 attribution to both ``sengtha/khmer-tts-female-v2``
and the DDD-Cambodia speech corpus.

Usage (requires ``pip install huggingface_hub`` and ``HF_TOKEN`` or ``hf auth login``):
    python scripts/repackage_onnx_model.py --target-repo mrryoutchengdev/khmer-voice-tts-small --upload
    # Or prepare local files only without uploading:
    python scripts/repackage_onnx_model.py --target-repo mrryoutchengdev/khmer-voice-tts-small --out-dir ./model_export
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

SOURCE_REPO = "sengtha/khmer-tts-female-v2"
SOURCE_FILES = ("khmer_tts_v3.onnx", "tts_meta.json", "config.json")


def build_model_card(target_repo: str, model_title: str, model_filename: str) -> str:
    return f"""---
language:
  - km
license: cc-by-sa-4.0
tags:
  - khmer
  - text-to-speech
  - tts
  - vits
  - onnx
  - onnxruntime
  - on-device
  - android
base_model: {SOURCE_REPO}
---

# {model_title}

On-device offline **Khmer Text-to-Speech (TTS)** VITS model packaged in ONNX format for **[{target_repo.split('/')[0]}/khmer-voice](https://github.com/mrryoutchengdev/khmer-voice)** (Android APK & lightweight CPU inference).

## Files

| File | Description |
| :--- | :--- |
| `khmer_multi_v1.onnx` | **6-Voice Multi-Speaker VITS ONNX** (`22,050 Hz` mono, `sid` + native `scales`, CC-BY-SA-4.0, 36.6h DDD dataset) |
| `khmer_multi_v1_meta.json` | 81-symbol Khmer vocabulary, speaker ID map (`0..9`), and default VITS scales |
| `{model_filename}` | Legacy female VITS ONNX model (`length_scale=1.15`, `noise_scale=0.5`, `noise_scale_w=0.6`, 22,050 Hz mono, CC-BY-SA-4.0) |
| `tts_meta.json` | Female model grapheme vocabulary, blank symbol (`@`), and sample rate metadata |
| `coqui_config.json` | Original female model Coqui training configuration (renamed to avoid HF config warning) |
| `male.onnx` | Legacy male VITS ONNX model exported from `sengtha/khmer-tts-male-v2` (16,000 Hz mono) |
| `male_meta.json` | Male model vocabulary, `blank_id`, `unk_id`, and sample rate metadata |

## Quick Usage (ONNX Runtime)

```python
import json
import numpy as np
import onnxruntime as ort
import soundfile as sf

meta = json.load(open("tts_meta.json", encoding="utf-8"))
id_of = {{ch: i for i, ch in enumerate(meta["vocab"])}}
blank = id_of[meta["blank"]]

def encode(text: str) -> list[int]:
    ids = [id_of[c] for c in text if c in id_of]
    if not meta.get("add_blank", True):
        return ids
    out = [blank]
    for idx in ids:
        out.extend([idx, blank])
    return out

session = ort.InferenceSession("{model_filename}")
x = np.array([encode("សួស្តី កម្ពុជា!")], dtype=np.int64)
x_len = np.array([x.shape[1]], dtype=np.int64)
audio = session.run(None, {{"x": x, "x_lengths": x_len}})[0]
sf.write("out.wav", np.asarray(audio).squeeze(), meta["sample_rate"])
```

## Android Integration (`khmer-voice`)

Direct file URLs for `OfflineKhmerTts.kt`:
- 6-Voice Pack model: `https://huggingface.co/{target_repo}/resolve/main/khmer_multi_v1.onnx`
- 6-Voice Pack metadata: `https://huggingface.co/{target_repo}/resolve/main/khmer_multi_v1_meta.json`
- Legacy female model: `https://huggingface.co/{target_repo}/resolve/main/{model_filename}`
- Legacy female metadata: `https://huggingface.co/{target_repo}/resolve/main/tts_meta.json`
- Legacy male model: `https://huggingface.co/{target_repo}/resolve/main/male.onnx`
- Legacy male metadata: `https://huggingface.co/{target_repo}/resolve/main/male_meta.json`

## Attribution & License

- **6-Voice Pack (`khmer_multi_v1.onnx`, `khmer_multi_v1_meta.json`):** Exported to ONNX from **[Lykheang/khmer_vits_tts_v1](https://huggingface.co/Lykheang/khmer_vits_tts_v1)** (code: [LykheangPeng/Khmer_VITs_TTS](https://github.com/LykheangPeng/Khmer_VITs_TTS), MIT), trained on the **Khmer ASR Cultural Dataset by Digital Divide Data** (36.6h, 10 speakers). License: **CC-BY-SA-4.0**.
- **Legacy female voice (`{model_filename}`, `tts_meta.json`):** Repackaged from **[{SOURCE_REPO}](https://huggingface.co/{SOURCE_REPO})**, trained on the **DDD-Cambodia** speech corpus using Coqui TTS / VITS (Kim et al., 2021). License: **CC-BY-SA-4.0**.
- **Legacy male voice (`male.onnx`, `male_meta.json`):** Exported to ONNX from **[sengtha/khmer-tts-male-v2](https://huggingface.co/sengtha/khmer-tts-male-v2)** (Transformers VITS, 16 kHz; upstream license unspecified — credit to `sengtha`).
- **Changes made:** Repackaged/exported for `khmer-voice` on-device Android integration with dynamic ONNX axes, speaker/scale inputs, and model card documentation.
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clone/repackage sengtha/khmer-tts-female-v2 ONNX files into a new HF repo."
    )
    parser.add_argument(
        "--target-repo",
        default="mrryoutchengdev/khmer-voice-tts-small",
        help="Target Hugging Face repo ID (default: mrryoutchengdev/khmer-voice-tts-small).",
    )
    parser.add_argument(
        "--model-title",
        default="Khmer Voice TTS Small (ONNX)",
        help="Human-friendly title for the README model card.",
    )
    parser.add_argument(
        "--model-filename",
        default="model.onnx",
        help="Filename for the exported ONNX model in the new repo (default: model.onnx).",
    )
    parser.add_argument(
        "--out-dir",
        default="./model_export",
        help="Local staging directory (default: ./model_export).",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the target Hugging Face repo as private.",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Create the target Hugging Face repo and upload files automatically.",
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "Install huggingface_hub first: pip install huggingface_hub"
        ) from exc

    target_repo = args.target_repo.strip()
    if "/" not in target_repo:
        raise ValueError("--target-repo must be in '<owner>/<repo>' format.")
    model_title = args.model_title.strip() or target_repo.split("/", 1)[1]
    model_filename = args.model_filename.strip()
    if not model_filename.endswith(".onnx"):
        raise ValueError("--model-filename must end with '.onnx'.")

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading source files from {SOURCE_REPO}...")
    for fname in SOURCE_FILES:
        try:
            cached = Path(hf_hub_download(repo_id=SOURCE_REPO, filename=fname))
        except Exception as exc:
            if fname == "config.json":
                print(f"Skipping optional {fname}: {exc}")
                continue
            raise
        if fname == "khmer_tts_v3.onnx":
            dest_name = model_filename
        elif fname == "config.json":
            dest_name = "coqui_config.json"
        else:
            dest_name = fname
        dest_path = out_dir / dest_name
        if fname == "config.json":
            raw_text = cached.read_text(encoding="utf-8", errors="replace")
            try:
                parsed = json.loads(raw_text)
                dest_path.write_text(json.dumps(parsed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            except json.JSONDecodeError:
                # Strip simple trailing commas before } or ] and retry strict JSON
                cleaned = re.sub(r",\s*([}\]])", r"\1", raw_text)
                try:
                    parsed = json.loads(cleaned)
                    dest_path.write_text(json.dumps(parsed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                except json.JSONDecodeError:
                    dest_path.write_text(raw_text, encoding="utf-8")
        else:
            shutil.copy2(cached, dest_path)
        size_mb = dest_path.stat().st_size / (1024.0 * 1024.0)
        print(f"  Staged {dest_name} ({size_mb:.2f} MB)")

    card = build_model_card(target_repo, model_title, model_filename)
    readme_path = out_dir / "README.md"
    readme_path.write_text(card, encoding="utf-8")
    print(f"  Wrote CC-BY-SA-4.0 model card to {readme_path}")

    if args.upload:
        token = os.getenv("HF_TOKEN") or None
        api = HfApi(token=token)
        api.create_repo(
            repo_id=target_repo,
            repo_type="model",
            private=args.private,
            exist_ok=True,
        )
        print(f"Uploading {out_dir} to https://huggingface.co/{target_repo} ...")
        api.upload_folder(
            repo_id=target_repo,
            repo_type="model",
            folder_path=str(out_dir),
            commit_message=f"Repackage {SOURCE_REPO} ONNX model for khmer-voice (CC-BY-SA-4.0)",
        )
        try:
            api.delete_file(
                path_in_repo="config.json",
                repo_id=target_repo,
                repo_type="model",
                commit_message="Remove non-Transformers config.json (renamed to coqui_config.json)",
            )
            print("  Removed stale config.json to clear HF Configuration Parsing Warning.")
        except Exception:
            pass
        print("Upload complete!")

    print("\nAndroid OfflineKhmerTts.kt URLs:")
    print(f'  MODEL_URL = "https://huggingface.co/{target_repo}/resolve/main/{model_filename}"')
    print(f'  META_URL  = "https://huggingface.co/{target_repo}/resolve/main/tts_meta.json"')


if __name__ == "__main__":
    main()
