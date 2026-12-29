"""Voice profile management for Khmer character presets and custom uploads."""

from __future__ import annotations

import json
import logging
import re
import shutil
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

PROFILES_METADATA_FILE = "profiles.json"
SUPPORTED_AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".ogg", ".m4a")
_SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")

# Built-in fallback descriptions if profiles.json does not define a preset.
BUILTIN_DESCRIPTIONS: dict[str, str] = {
    "male_deep": (
        "A deep, serious, calm adult male voice with rich baritone resonance, "
        "speaking clearly and steadily"
    ),
    "female_light": (
        "A light, bright, friendly young female voice with warm, natural "
        "and welcoming intonation"
    ),
}


def sanitize_voice_name(name: str) -> str:
    """Validate and return a safe voice profile identifier."""
    cleaned = name.strip()
    if not _SAFE_NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid voice name {name!r}. Use 1-64 characters: letters, digits, '_' or '-' "
            "(starting with a letter or digit)."
        )
    return cleaned


def is_silent_or_placeholder_wav(wav_path: Path | None, rms_threshold: float = 1e-4) -> bool:
    """Return True if *wav_path* is missing, unreadable, empty, or effectively silent."""
    if wav_path is None or not wav_path.is_file():
        return True

    if wav_path.stat().st_size <= 44:
        return True

    # Fast path using soundfile if available (supports WAV, FLAC, OGG, etc.)
    try:
        import soundfile as sf

        data, _ = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if data.size == 0:
            return True
        rms = float(np.sqrt(np.mean(np.square(data))))
        return rms < rms_threshold
    except Exception:
        pass

    # Fallback using stdlib wave for 16-bit PCM WAV files
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            if not frames or wf.getsampwidth() != 2:
                return wf.getnframes() == 0
            samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            if samples.size == 0:
                return True
            rms = float(np.sqrt(np.mean(np.square(samples))))
            return rms < rms_threshold
    except Exception:
        # Unreadable via wave/sf (e.g., mp3 without libsndfile support) -> assume real audio
        return False


@dataclass
class VoiceProfile:
    """Represents a Khmer TTS voice character preset."""

    name: str
    display_name: str = ""
    description: str = ""
    language: str = "km"
    gender: str = ""
    audio_path: Path | None = None
    transcript: str = ""
    default_pitch_semitones: float = 0.0
    default_speed: float = 1.0
    default_style: str = ""
    notes: str = ""
    is_placeholder: bool = False

    def __post_init__(self) -> None:
        if not self.display_name:
            self.display_name = self.name.replace("_", " ").title()
        if isinstance(self.audio_path, str):
            self.audio_path = Path(self.audio_path)
        self.is_placeholder = is_silent_or_placeholder_wav(self.audio_path)

    @property
    def has_reference_audio(self) -> bool:
        """True if a real (non-silent, existing) reference audio clip is attached."""
        return (
            self.audio_path is not None
            and self.audio_path.is_file()
            and not self.is_placeholder
        )

    @property
    def cloning_mode(self) -> str:
        """Return the effective VoxCPM2 synthesis mode for this profile."""
        if self.has_reference_audio and self.transcript.strip():
            return "ultimate_clone"
        if self.has_reference_audio:
            return "controllable_clone"
        if self.description.strip():
            return "voice_design"
        return "zero_shot"

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata suitable for ``profiles.json`` or JSON APIs."""
        data = asdict(self)
        data["audio_path"] = str(self.audio_path) if self.audio_path else None
        data["has_reference_audio"] = self.has_reference_audio
        data["cloning_mode"] = self.cloning_mode
        return data


class VoiceManager:
    """Discovers, loads, adds, and removes voice presets in a ``voices/`` folder."""

    def __init__(self, voices_dir: Path | str) -> None:
        self.voices_dir = Path(voices_dir).expanduser().resolve()

    def _metadata_path(self) -> Path:
        return self.voices_dir / PROFILES_METADATA_FILE

    def _load_metadata(self) -> dict[str, dict[str, Any]]:
        meta_path = self._metadata_path()
        if not meta_path.is_file():
            return {}
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to read %s: %s", meta_path, exc)
            return {}

    def _save_metadata(self, metadata: dict[str, dict[str, Any]]) -> None:
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self._metadata_path()
        meta_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _find_audio_file(self, name: str, meta: dict[str, Any]) -> Path | None:
        audio_file = meta.get("audio_file")
        if audio_file:
            candidate = self.voices_dir / audio_file
            if candidate.is_file():
                return candidate
        for ext in SUPPORTED_AUDIO_EXTENSIONS:
            candidate = self.voices_dir / f"{name}{ext}"
            if candidate.is_file():
                return candidate
        return None

    def _find_transcript(self, name: str, meta: dict[str, Any]) -> str:
        transcript_file = meta.get("transcript_file")
        candidates: list[Path] = []
        if transcript_file:
            candidates.append(self.voices_dir / transcript_file)
        candidates.append(self.voices_dir / f"{name}.txt")
        for path in candidates:
            if path.is_file():
                return path.read_text(encoding="utf-8").strip()
        return str(meta.get("transcript", "")).strip()

    def list_profiles(self) -> list[VoiceProfile]:
        """Return all discovered voice profiles sorted by name."""
        metadata = self._load_metadata()
        names: set[str] = set(metadata.keys())

        if self.voices_dir.is_dir():
            for entry in self.voices_dir.iterdir():
                if not entry.is_file():
                    continue
                if entry.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
                    names.add(entry.stem)
                elif entry.suffix.lower() == ".txt" and entry.stem.lower() != "readme":
                    names.add(entry.stem)

        # Ensure built-in presets remain discoverable even if voices_dir is empty.
        if not names:
            names.update(BUILTIN_DESCRIPTIONS.keys())

        profiles: list[VoiceProfile] = []
        for name in sorted(names):
            try:
                profiles.append(self.get_profile(name))
            except ValueError:
                logger.debug("Skipping invalid voice entry: %s", name)
        return profiles

    def list_names(self) -> list[str]:
        """Return sorted list of available voice preset names."""
        return [profile.name for profile in self.list_profiles()]

    def get_profile(self, name: str) -> VoiceProfile:
        """Load a single :class:`VoiceProfile` by preset name."""
        safe_name = sanitize_voice_name(name)
        metadata = self._load_metadata()
        meta = metadata.get(safe_name, {})

        audio_path = self._find_audio_file(safe_name, meta)
        transcript = self._find_transcript(safe_name, meta)
        description = str(
            meta.get("description") or BUILTIN_DESCRIPTIONS.get(safe_name, "")
        ).strip()

        if safe_name not in metadata and audio_path is None and not transcript and not description:
            available = ", ".join(self.list_names()) or "(none)"
            raise KeyError(
                f"Voice preset {safe_name!r} not found in {self.voices_dir}. "
                f"Available voices: {available}"
            )

        return VoiceProfile(
            name=safe_name,
            display_name=str(meta.get("display_name") or safe_name.replace("_", " ").title()),
            description=description,
            language=str(meta.get("language") or "km"),
            gender=str(meta.get("gender") or ""),
            audio_path=audio_path,
            transcript=transcript,
            default_pitch_semitones=float(meta.get("default_pitch_semitones", 0.0)),
            default_speed=float(meta.get("default_speed", 1.0)),
            default_style=str(meta.get("default_style") or ""),
            notes=str(meta.get("notes") or ""),
        )

    def add_profile(
        self,
        name: str,
        audio_path: Path | str | None = None,
        transcript: str = "",
        *,
        display_name: str = "",
        description: str = "",
        gender: str = "",
        language: str = "km",
        default_pitch_semitones: float = 0.0,
        default_speed: float = 1.0,
        default_style: str = "",
        notes: str = "",
        overwrite: bool = True,
    ) -> VoiceProfile:
        """Save a new voice profile (copying reference audio and writing transcript/metadata)."""
        safe_name = sanitize_voice_name(name)
        metadata = self._load_metadata()

        if safe_name in metadata and not overwrite:
            raise FileExistsError(f"Voice preset {safe_name!r} already exists.")

        self.voices_dir.mkdir(parents=True, exist_ok=True)
        entry: dict[str, Any] = {
            "display_name": display_name.strip() or safe_name.replace("_", " ").title(),
            "description": description.strip(),
            "language": language.strip() or "km",
            "gender": gender.strip(),
            "default_pitch_semitones": float(default_pitch_semitones),
            "default_speed": float(default_speed),
            "default_style": default_style.strip(),
            "notes": notes.strip(),
        }

        if audio_path is not None:
            src = Path(audio_path).expanduser().resolve()
            if not src.is_file():
                raise FileNotFoundError(f"Reference audio file not found: {src}")
            ext = src.suffix.lower() or ".wav"
            if ext not in SUPPORTED_AUDIO_EXTENSIONS:
                raise ValueError(
                    f"Unsupported audio format {ext!r}. "
                    f"Supported: {', '.join(SUPPORTED_AUDIO_EXTENSIONS)}"
                )
            dest = self.voices_dir / f"{safe_name}{ext}"
            if src != dest:
                shutil.copy2(src, dest)
            entry["audio_file"] = dest.name
        elif audio_path is None and safe_name in metadata and "audio_file" in metadata[safe_name]:
            entry["audio_file"] = metadata[safe_name]["audio_file"]

        transcript_text = transcript.strip()
        if transcript_text:
            txt_path = self.voices_dir / f"{safe_name}.txt"
            txt_path.write_text(transcript_text + "\n", encoding="utf-8")
            entry["transcript_file"] = txt_path.name
        elif safe_name in metadata and "transcript_file" in metadata[safe_name]:
            entry["transcript_file"] = metadata[safe_name]["transcript_file"]

        metadata[safe_name] = entry
        self._save_metadata(metadata)
        return self.get_profile(safe_name)

    def remove_profile(self, name: str, *, delete_files: bool = True) -> bool:
        """Delete a voice profile from metadata and optionally remove its audio/transcript files."""
        safe_name = sanitize_voice_name(name)
        metadata = self._load_metadata()
        existed = safe_name in metadata
        meta = metadata.pop(safe_name, {})

        if delete_files and self.voices_dir.is_dir():
            targets: list[Path] = []
            if meta.get("audio_file"):
                targets.append(self.voices_dir / meta["audio_file"])
            if meta.get("transcript_file"):
                targets.append(self.voices_dir / meta["transcript_file"])
            for ext in (*SUPPORTED_AUDIO_EXTENSIONS, ".txt"):
                targets.append(self.voices_dir / f"{safe_name}{ext}")
            for target in targets:
                if target.is_file():
                    target.unlink()
                    existed = True

        if existed:
            self._save_metadata(metadata)
        return existed
