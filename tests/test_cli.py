"""Smoke tests for the khmer-voice CLI."""

from __future__ import annotations

import json
from pathlib import Path

from khmer_voice.cli import main


def test_cli_voices_list_json(capsys) -> None:
    rc = main(["voices", "list", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    names = {item["name"] for item in payload}
    assert {"male_deep", "female_light"}.issubset(names)


def test_cli_speak_mock(tmp_path: Path) -> None:
    out = tmp_path / "cli_out.wav"
    rc = main(["speak", "សួស្តី", "--voice", "male_deep", "--backend", "mock", "-o", str(out)])
    assert rc == 0
    assert out.is_file()
    assert out.stat().st_size > 44
