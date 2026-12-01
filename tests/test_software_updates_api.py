from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from axiom.api import diagnostics
from axiom.core import updater


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(diagnostics.router)
    return TestClient(app)


def _status(*, channel: str = "beta", update_available: bool = True, supported: bool = True) -> dict:
    return {
        "channel": channel,
        "current_version": "0.3.0-beta.8",
        "latest_version": "0.4.0-beta.1" if update_available else "0.3.0-beta.8",
        "update_available": update_available,
        "release": {
            "tag_name": "v0.4.0-beta.1",
            "name": "AXIOM Beta 1",
            "html_url": "https://github.com/manit6752025/AXIOM-AI/releases/tag/v0.4.0-beta.1",
            "published_at": "2026-12-01T00:00:00Z",
            "prerelease": True,
        },
        "installation": {
            "channel": "linux_onedir",
            "label": "Linux standalone bundle",
            "release_tag": "v0.3.0-beta.8",
            "source_ref": "v0.3.0-beta.8",
            "release_channel": channel,
            "update_supported": supported,
            "detection": "installer_marker",
        },
        "update_method": "linux_onedir",
    }


def test_update_status_uses_installation_default_and_redacts_install_paths(monkeypatch):
    captured = []

    def fake_status(version, channel=None):
        captured.append((version, channel))
        return _status(channel="stable")

    monkeypatch.setattr(diagnostics.updater, "get_update_status", fake_status)
    response = _client().get("/api/diagnostics/update")

    assert response.status_code == 200
    assert captured == [(diagnostics.__version__, None)]
    assert response.json()["channel"] == "stable"
    assert response.json()["installation"]["label"] == "Linux standalone bundle"
    assert "install_root" not in response.text
    assert "/home/" not in response.text


def test_update_apply_requires_strict_explicit_confirmation(monkeypatch):
    monkeypatch.setattr(diagnostics.updater, "get_update_status", lambda *args, **kwargs: _status())
    client = _client()

    denied = client.post("/api/diagnostics/update", json={"confirm": False})
    assert denied.status_code == 400
    malformed = client.post("/api/diagnostics/update", json={"confirm": 1})
    assert malformed.status_code == 422
    assert client.post("/api/diagnostics/update", json={"confirm": True, "unexpected": True}).status_code == 422


def test_update_apply_dispatches_detected_installation_and_returns_effective_channel(monkeypatch):
    installation = {
        "channel": "linux_onedir",
        "release_tag": "v0.3.0-beta.8",
        "release_channel": "beta",
        "install_root": "/private/install/axiom",
        "update_supported": True,
    }
    status = _status(channel="beta")
    calls = []
    monkeypatch.setattr(diagnostics.updater, "get_update_status", lambda *args, **kwargs: status)
    monkeypatch.setattr(diagnostics.updater, "detect_installation", lambda: installation)
    monkeypatch.setattr(
        diagnostics.updater,
        "download_and_install_for_installation",
        lambda version, detected, *, release_channel=None: calls.append((version, detected, release_channel)) or {
            "installed_version": version,
            "distribution": "linux_onedir",
            "verified_sha256": "a" * 64,
            "user_data_preserved": True,
            "restart_required": True,
            "activation": "atomic_symlink_swap",
        },
    )

    response = _client().post("/api/diagnostics/update", json={"confirm": True})

    assert response.status_code == 200
    assert response.json()["status"] == "installed"
    assert response.json()["channel"] == "beta"
    assert response.json()["target_version"] == "0.4.0-beta.1"
    assert calls == [("0.4.0-beta.1", installation, "beta")]
    assert "/private/install" not in response.text
    assert response.json()["result"]["user_data_preserved"] is True


def test_update_apply_rejects_unavailable_and_manual_source_updates(monkeypatch):
    client = _client()
    monkeypatch.setattr(
        diagnostics.updater,
        "get_update_status",
        lambda *args, **kwargs: _status(update_available=False),
    )
    unavailable = client.post("/api/diagnostics/update", json={"confirm": True})
    assert unavailable.status_code == 409

    monkeypatch.setattr(
        diagnostics.updater,
        "get_update_status",
        lambda *args, **kwargs: _status(supported=False),
    )
    manual = client.post("/api/diagnostics/update", json={"confirm": True})
    assert manual.status_code == 409
