"""Unit tests for the optional FastAPI REST API server."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from khmer_voice.api import create_api_app  # noqa: E402


def test_api_health_and_voices_and_speak() -> None:
    app = create_api_app(backend="mock")
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert "male_deep" in body["voices"]

    r_voices = client.get("/voices")
    assert r_voices.status_code == 200
    names = {v["name"] for v in r_voices.json()["voices"]}
    assert {"male_deep", "female_light"}.issubset(names)

    r_speak = client.post(
        "/speak",
        json={"text": "សួស្តី", "voice": "male_deep", "output_format": "wav"},
    )
    assert r_speak.status_code == 200
    assert r_speak.headers["content-type"].startswith("audio/wav")
    assert len(r_speak.content) > 44


def test_api_key_enforcement() -> None:
    app = create_api_app(backend="mock", api_key="secret123")
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/voices").status_code == 401
    assert client.get("/voices", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/voices", headers={"X-API-Key": "secret123"}).status_code == 200
