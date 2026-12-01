"""Tests for safe release discovery, wheel verification and package installation."""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from axiom.core import updater


def _wheel(version: str = "9.9.9", *, tamper_record: bool = False, unsafe_member: bool = False) -> bytes:
    stream = io.BytesIO()
    dist_info = f"axiom_all-{version}.dist-info"
    files = {
        f"{dist_info}/METADATA": (
            f"Metadata-Version: 2.1\nName: axiom-all\nVersion: {version}\n\n"
        ).encode("utf-8"),
        f"{dist_info}/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        "axiom/__init__.py": b'"""AXIOM test wheel."""\n',
        "axiom/webui/index.html": b"<main>AXIOM</main>",
    }
    if unsafe_member:
        files["../outside.txt"] = b"must not be installed"
    rows = []
    for name, payload in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode("ascii")
        rows.append([name, f"sha256={digest}", str(len(payload))])
    rows.append([f"{dist_info}/RECORD", "", ""])
    record = io.StringIO(newline="")
    csv.writer(record, lineterminator="\n").writerows(rows)
    files[f"{dist_info}/RECORD"] = record.getvalue().encode("utf-8")
    if tamper_record:
        files["axiom/__init__.py"] = b"tampered after RECORD creation\n"
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in files.items():
            archive.writestr(name, payload)
    return stream.getvalue()

def test_semantic_release_comparison_handles_numeric_beta_tags_and_stable_releases():
    assert updater.compare_versions("0.3.0-beta.10", "0.3.0-beta.9") > 0
    assert updater.compare_versions("0.3.0", "0.3.0-beta.99") > 0
    assert updater.compare_versions("0.4.0-beta.1", "0.3.9") > 0
    assert updater.compare_versions("v0.3.0-beta.7", "0.3.0-beta.7") == 0


def test_latest_release_skips_drafts_and_selects_channel(monkeypatch):
    release_list = [
        {"tag_name": "v0.4.0-beta.2", "draft": False, "prerelease": True},
        {"tag_name": "v0.3.0", "draft": False, "prerelease": False},
        {"tag_name": "v9.0.0", "draft": True, "prerelease": False},
    ]
    monkeypatch.setattr(
        updater,
        "_read_url",
        lambda url, **kwargs: json.dumps(release_list).encode("utf-8"),
    )
    assert updater.fetch_latest_release("beta")["tag_name"] == "v0.4.0-beta.2"
    assert updater.fetch_latest_release("stable")["tag_name"] == "v0.3.0"


def test_check_for_update_reports_current_build_ahead_of_release(monkeypatch):
    monkeypatch.setattr(
        updater,
        "fetch_latest_release",
        lambda channel: {"tag_name": "v0.3.0-beta.7", "name": "Beta 7", "html_url": "https://example.invalid"},
    )
    result = updater.check_for_update("0.3.0-beta.8", "beta")
    assert result["update_available"] is False
    assert result["latest_version"] == "0.3.0-beta.7"


def test_download_and_install_verifies_wheel_and_uses_current_python(monkeypatch):
    wheel = _wheel()
    digest = hashlib.sha256(wheel).hexdigest()
    pypi = {
        "info": {"name": "axiom-all", "version": "9.9.9"},
        "urls": [{
            "packagetype": "bdist_wheel",
            "filename": "axiom_all-9.9.9-py3-none-any.whl",
            "url": "https://files.pythonhosted.org/axiom.whl",
            "digests": {"sha256": digest},
            "yanked": False,
        }],
    }

    def fake_urlopen(request, timeout=20):
        url = request.full_url
        if urlsplit(url).hostname == "pypi.org":
            return io.BytesIO(json.dumps(pypi).encode("utf-8"))
        return io.BytesIO(wheel)

    monkeypatch.setattr(updater, "urlopen", fake_urlopen)
    commands = []

    def fake_run(command, *, check, timeout):
        commands.append(command)
        downloaded_wheel = command[-1]
        with zipfile.ZipFile(downloaded_wheel) as archive:
            assert "axiom/webui/index.html" in archive.namelist()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(updater.subprocess, "run", fake_run)
    result = updater.download_and_install("9.9.9")
    assert result["verified_sha256"] == digest
    assert result["user_data_preserved"] is True
    assert result["restart_required"] is True
    assert commands[0][0:5] == [
        updater.sys.executable, "-m", "pip", "install", "--upgrade",
    ]
    assert "--no-input" in commands[0]


def test_download_rejects_bad_hash_before_invoking_pip(monkeypatch):
    wheel = _wheel()
    pypi = {
        "info": {"name": "axiom-all", "version": "9.9.9"},
        "urls": [{
            "packagetype": "bdist_wheel",
            "filename": "axiom_all-9.9.9-py3-none-any.whl",
            "url": "https://files.pythonhosted.org/axiom.whl",
            "digests": {"sha256": "0" * 64},
            "yanked": False,
        }],
    }

    def fake_urlopen(request, timeout=20):
        if urlsplit(request.full_url).hostname == "pypi.org":
            return io.BytesIO(json.dumps(pypi).encode("utf-8"))
        return io.BytesIO(wheel)

    monkeypatch.setattr(updater, "urlopen", fake_urlopen)
    monkeypatch.setattr(updater.subprocess, "run", lambda *args, **kwargs: pytest.fail("pip must not run"))
    with pytest.raises(updater.UpdateError, match="SHA-256"):
        updater.download_and_install("9.9.9")


def test_wheel_rejects_wrong_package_or_missing_webui():
    invalid = io.BytesIO()
    with zipfile.ZipFile(invalid, "w") as archive:
        archive.writestr("other.dist-info/METADATA", "Name: other\nVersion: 9.9.9\n\n")
    with pytest.raises(updater.UpdateError, match="does not match"):
        updater._validate_wheel(invalid.getvalue(), "9.9.9")


def test_download_rejects_wheel_record_tampering_before_invoking_pip(monkeypatch):
    wheel = _wheel(tamper_record=True)
    digest = hashlib.sha256(wheel).hexdigest()
    pypi = {
        "info": {"name": "axiom-all", "version": "9.9.9"},
        "urls": [{
            "packagetype": "bdist_wheel",
            "filename": "axiom_all-9.9.9-py3-none-any.whl",
            "url": "https://files.pythonhosted.org/axiom.whl",
            "digests": {"sha256": digest},
            "yanked": False,
        }],
    }

    def fake_urlopen(request, timeout=20):
        if urlsplit(request.full_url).hostname == "pypi.org":
            return io.BytesIO(json.dumps(pypi).encode("utf-8"))
        return io.BytesIO(wheel)

    monkeypatch.setattr(updater, "urlopen", fake_urlopen)
    monkeypatch.setattr(updater.subprocess, "run", lambda *args, **kwargs: pytest.fail("pip must not run"))
    with pytest.raises(updater.UpdateError, match="RECORD/archive inspection"):
        updater.download_and_install("9.9.9")


def test_download_rejects_wheel_archive_traversal_before_invoking_pip(monkeypatch):
    wheel = _wheel(unsafe_member=True)
    digest = hashlib.sha256(wheel).hexdigest()
    pypi = {
        "info": {"name": "axiom-all", "version": "9.9.9"},
        "urls": [{
            "packagetype": "bdist_wheel",
            "filename": "axiom_all-9.9.9-py3-none-any.whl",
            "url": "https://files.pythonhosted.org/axiom.whl",
            "digests": {"sha256": digest},
            "yanked": False,
        }],
    }

    def fake_urlopen(request, timeout=20):
        if urlsplit(request.full_url).hostname == "pypi.org":
            return io.BytesIO(json.dumps(pypi).encode("utf-8"))
        return io.BytesIO(wheel)

    monkeypatch.setattr(updater, "urlopen", fake_urlopen)
    monkeypatch.setattr(updater.subprocess, "run", lambda *args, **kwargs: pytest.fail("pip must not run"))
    with pytest.raises(updater.UpdateError, match="RECORD/archive inspection"):
        updater.download_and_install("9.9.9")


def test_download_rejects_non_pypi_wheel_host_before_fetching(monkeypatch):
    pypi = {
        "info": {"name": "axiom-all", "version": "9.9.9"},
        "urls": [{
            "packagetype": "bdist_wheel",
            "filename": "axiom_all-9.9.9-py3-none-any.whl",
            "url": "https://attacker.example/axiom.whl",
            "digests": {"sha256": "a" * 64},
            "yanked": False,
        }],
    }
    calls = []

    def fake_urlopen(request, timeout=20):
        calls.append(request.full_url)
        return io.BytesIO(json.dumps(pypi).encode("utf-8"))

    monkeypatch.setattr(updater, "urlopen", fake_urlopen)
    monkeypatch.setattr(updater.subprocess, "run", lambda *args, **kwargs: pytest.fail("pip must not run"))
    with pytest.raises(updater.UpdateError, match="trusted HTTPS package-file host"):
        updater.download_and_install("9.9.9")
    assert len(calls) == 1 and urlsplit(calls[0]).hostname == "pypi.org"


def test_release_tags_normalize_to_canonical_pypi_prerelease_versions():
    assert updater.pypi_version_for_release("v0.3.0-beta.7") == "0.3.0b7"
    assert updater.pypi_version_for_release("0.3.0-beta.10") == "0.3.0b10"
    assert updater.pypi_version_for_release("0.3.0-alpha.2") == "0.3.0a2"
    assert updater.pypi_version_for_release("0.3.0-rc.3") == "0.3.0rc3"
    assert updater.pypi_version_for_release("0.3.0") == "0.3.0"


def test_download_uses_pep440_version_for_pypi_and_wheel_metadata(monkeypatch):
    version = "0.3.0-beta.7"
    normalized = "0.3.0b7"
    wheel = _wheel(normalized)
    digest = hashlib.sha256(wheel).hexdigest()
    pypi = {
        "info": {"name": "axiom-all", "version": normalized},
        "urls": [{
            "packagetype": "bdist_wheel",
            "filename": f"axiom_all-{normalized}-py3-none-any.whl",
            "url": "https://files.pythonhosted.org/axiom.whl",
            "digests": {"sha256": digest},
            "yanked": False,
        }],
    }
    requests = []

    def fake_urlopen(request, timeout=20):
        requests.append(request.full_url)
        if urlsplit(request.full_url).hostname == "pypi.org":
            parsed_request_url = urlsplit(request.full_url)
            assert parsed_request_url.hostname == "pypi.org"
            assert parsed_request_url.path == f"/pypi/axiom-all/{normalized}/json"
            return io.BytesIO(json.dumps(pypi).encode("utf-8"))
        return io.BytesIO(wheel)

    monkeypatch.setattr(updater, "urlopen", fake_urlopen)
    installed = []
    monkeypatch.setattr(
        updater.subprocess,
        "run",
        lambda command, *, check, timeout: installed.append(command) or SimpleNamespace(returncode=0),
    )
    result = updater.download_and_install(version)
    assert result["installed_version"] == version
    assert result["verified_sha256"] == digest
    assert urlsplit(requests[0]).hostname == "pypi.org" and urlsplit(requests[0]).path.endswith(f"/{normalized}/json")
    assert installed and installed[0][-1].endswith(f"axiom_all-{normalized}-py3-none-any.whl")


def test_release_version_normalization_rejects_unsupported_prerelease_forms():
    with pytest.raises(updater.UpdateError, match="Unsupported AXIOM prerelease label"):
        updater.pypi_version_for_release("0.3.0-preview.1")


def _linux_bundle(*, unsafe_member: str | None = None) -> bytes:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        root = tarfile.TarInfo("AXIOM/")
        root.type = tarfile.DIRTYPE
        archive.addfile(root)
        executable = tarfile.TarInfo("AXIOM/AXIOM")
        executable.mode = 0o755
        executable.size = 6
        archive.addfile(executable, io.BytesIO(b"AXIOM!"))
        if unsafe_member:
            unsafe = tarfile.TarInfo(unsafe_member)
            unsafe.size = 1
            archive.addfile(unsafe, io.BytesIO(b"x"))
    return stream.getvalue()


def test_detect_installation_uses_nearby_installer_metadata(tmp_path, monkeypatch):
    root = tmp_path / "axiom"
    executable = root / "venv" / "bin" / "axiom"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    marker = {
        "schema_version": 1,
        "channel": "python_venv_source",
        "release_tag": "v0.3.0-beta.8",
        "source_ref": "v0.3.0-beta.8",
    }
    (root / updater.INSTALLER_MARKER).write_text(json.dumps(marker), encoding="utf-8")
    monkeypatch.setattr(updater.sys, "argv", [str(executable)])
    monkeypatch.setattr(updater.sys, "executable", str(executable))
    monkeypatch.setattr(updater.sys, "prefix", str(root / "venv"))
    monkeypatch.setattr(updater.sys, "base_prefix", str(tmp_path / "base"))
    monkeypatch.setattr(updater.sys, "platform", "linux")

    detected = updater.detect_installation()
    assert detected["channel"] == "python_venv_source"
    assert detected["release_tag"] == "v0.3.0-beta.8"
    assert Path(detected["install_root"]) == root
    public = updater.public_installation_info(detected)
    assert public["label"] == "Python virtual environment (release source)"
    assert "install_root" not in public
    assert "marker_path" not in public


def test_detect_installation_ignores_parent_marker_without_matching_install_layout(tmp_path, monkeypatch):
    executable = tmp_path / "bin" / "python"
    executable.parent.mkdir()
    executable.write_text("", encoding="utf-8")
    marker = {
        "schema_version": 1,
        "channel": "linux_onedir",
        "release_tag": "v0.3.0-beta.8",
        "source_ref": "v0.3.0-beta.8",
    }
    (tmp_path / updater.INSTALLER_MARKER).write_text(json.dumps(marker), encoding="utf-8")
    system_prefix = tmp_path / "system"
    system_prefix.mkdir()
    monkeypatch.setattr(updater.sys, "argv", [str(executable)])
    monkeypatch.setattr(updater.sys, "executable", str(executable))
    monkeypatch.setattr(updater.sys, "prefix", str(system_prefix))
    monkeypatch.setattr(updater.sys, "base_prefix", str(system_prefix))
    monkeypatch.setattr(updater.sys, "platform", "linux")

    detected = updater.detect_installation()
    assert detected["channel"] == "python_environment"
    assert detected["detection"] == "active_python_interpreter"


def test_custom_source_marker_is_detected_but_never_auto_updated(tmp_path, monkeypatch):
    root = tmp_path / "axiom"
    python = root / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    (root / updater.INSTALLER_MARKER).write_text(json.dumps({
        "schema_version": 1,
        "channel": "source_checkout",
        "release_tag": "v0.3.0-beta.8",
        "source_ref": "feature/custom-install",
        "release_channel": "beta",
    }), encoding="utf-8")
    monkeypatch.setattr(updater.sys, "argv", [str(python)])
    monkeypatch.setattr(updater.sys, "executable", str(python))
    monkeypatch.setattr(updater.sys, "prefix", str(root / "venv"))
    monkeypatch.setattr(updater.sys, "base_prefix", str(tmp_path / "base"))
    monkeypatch.setattr(updater.sys, "platform", "linux")

    detected = updater.detect_installation()
    assert detected["channel"] == "source_checkout"
    assert detected["source_ref"] == "feature/custom-install"
    assert detected["update_supported"] is False


def test_detect_installation_ignores_symlinked_metadata_marker(tmp_path, monkeypatch):
    root = tmp_path / "axiom"
    root.mkdir()
    real = tmp_path / "metadata.json"
    real.write_text(json.dumps({
        "schema_version": 1,
        "channel": "linux_onedir",
        "release_tag": "v0.3.0-beta.8",
        "source_ref": "v0.3.0-beta.8",
    }), encoding="utf-8")
    try:
        (root / updater.INSTALLER_MARKER).symlink_to(real)
    except OSError:
        pytest.skip("symlink creation unavailable")
    executable = tmp_path / "python"
    executable.write_text("", encoding="utf-8")
    monkeypatch.setattr(updater.sys, "argv", [str(executable)])
    monkeypatch.setattr(updater.sys, "executable", str(executable))
    monkeypatch.setattr(updater.sys, "prefix", str(tmp_path / "system"))
    monkeypatch.setattr(updater.sys, "base_prefix", str(tmp_path / "system"))
    monkeypatch.setattr(updater.sys, "platform", "linux")
    assert updater.detect_installation()["channel"] == "python_environment"


def test_linux_bundle_extraction_accepts_directory_entries_and_rejects_traversal(tmp_path):
    extracted = updater._extract_linux_bundle(_linux_bundle(), tmp_path / "safe")
    binary = extracted / "AXIOM"
    assert binary.is_file()
    assert binary.read_bytes() == b"AXIOM!"
    assert binary.stat().st_mode & 0o111

    with pytest.raises(updater.UpdateError, match="unsafe or duplicate path"):
        updater._extract_linux_bundle(_linux_bundle(unsafe_member="../outside"), tmp_path / "unsafe")


def test_linux_bundle_update_rejects_current_symlink_outside_release_root(tmp_path, monkeypatch):
    root = tmp_path / "install"
    releases = root / "releases"
    releases.mkdir(parents=True)
    outside = tmp_path / "outside" / "v0.3.0-beta.8"
    outside.mkdir(parents=True)
    (root / "current").symlink_to(outside, target_is_directory=True)

    monkeypatch.setattr(
        updater,
        "_release_asset_bytes",
        lambda *args, **kwargs: pytest.fail("unsafe current symlink must be rejected before download"),
    )
    with pytest.raises(updater.UpdateError, match="inside releases"):
        updater._install_linux_bundle("0.4.0-beta.1", {
            "channel": "linux_onedir",
            "install_root": str(root),
        })


def test_linux_bundle_update_restores_previous_release_when_marker_write_fails(tmp_path, monkeypatch):
    root = tmp_path / "install"
    releases = root / "releases"
    previous = releases / "v0.3.0-beta.8"
    previous.mkdir(parents=True)
    old_binary = previous / "AXIOM"
    old_binary.write_bytes(b"previous")
    old_binary.chmod(0o755)
    (root / "current").symlink_to(previous, target_is_directory=True)
    payload = _linux_bundle()
    monkeypatch.setattr(
        updater,
        "_release_asset_bytes",
        lambda *args, **kwargs: (payload, hashlib.sha256(payload).hexdigest()),
    )
    monkeypatch.setattr(
        updater,
        "_write_install_marker",
        lambda *args, **kwargs: (_ for _ in ()).throw(updater.UpdateError("marker write failed")),
    )

    with pytest.raises(updater.UpdateError, match="marker write failed"):
        updater._install_linux_bundle("0.4.0-beta.1", {
            "channel": "linux_onedir",
            "install_root": str(root),
        })

    assert (root / "current").resolve() == previous
    assert (root / "current" / "AXIOM").read_bytes() == b"previous"
    assert not (releases / "v0.4.0-beta.1").exists()


def test_linux_bundle_update_verifies_and_atomically_switches_current_link(tmp_path, monkeypatch):
    root = tmp_path / "install"
    releases = root / "releases"
    previous = releases / "v0.3.0-beta.8"
    previous.mkdir(parents=True)
    old_binary = previous / "AXIOM"
    old_binary.write_bytes(b"old")
    old_binary.chmod(0o755)
    releases.mkdir(exist_ok=True)
    (root / "current").symlink_to(previous, target_is_directory=True)
    payload = _linux_bundle()
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(updater, "_release_asset_bytes", lambda *args, **kwargs: (payload, digest))

    result = updater._install_linux_bundle("0.4.0-beta.1", {
        "channel": "linux_onedir",
        "install_root": str(root),
    })

    new_release = releases / "v0.4.0-beta.1"
    assert result["verified_sha256"] == digest
    assert result["activation"] == "atomic_symlink_swap"
    assert (root / "current").resolve() == new_release
    assert ((root / "current") / "AXIOM").read_bytes() == b"AXIOM!"
    assert old_binary.read_bytes() == b"old"
    metadata = json.loads((root / updater.INSTALLER_MARKER).read_text(encoding="utf-8"))
    assert metadata["release_tag"] == "v0.4.0-beta.1"


def test_windows_update_verifies_asset_and_stages_post_exit_rollback_script(tmp_path, monkeypatch):
    root = tmp_path / "windows-axiom"
    root.mkdir()
    executable = root / "AXIOM.exe"
    executable.write_bytes(b"old-windows-executable")
    payload = b"verified-new-windows-executable"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(updater, "_release_asset_bytes", lambda *args, **kwargs: (payload, digest))
    spawned = []
    monkeypatch.setattr(
        updater.subprocess,
        "Popen",
        lambda command, **kwargs: spawned.append((command, kwargs)) or SimpleNamespace(pid=1),
    )

    result = updater._install_windows_executable("0.4.0-beta.1", {
        "channel": "windows_exe",
        "install_root": str(root),
    })

    assert result["activation"] == "scheduled_after_process_exit"
    assert result["verified_sha256"] == digest
    assert list(root.glob("AXIOM.exe.new-*"))[0].read_bytes() == payload
    helper = list(root.glob(".axiom-update-*.ps1"))[0].read_text(encoding="utf-8")
    assert "Move-Item -LiteralPath $destination -Destination $backup" in helper
    assert "Move-Item -LiteralPath $backup -Destination $destination" in helper
    assert "AXIOM version check failed after update" in helper
    assert 'Get-Process -Name "AXIOM"' in helper
    assert "markerBackedUp" in helper
    assert "$markerPublished" in helper
    assert "Move-Item -LiteralPath $markerBackup -Destination $marker" in helper
    assert "markerBackedUp" in helper
    assert "$markerPublished" in helper
    assert "Move-Item -LiteralPath $markerBackup -Destination $marker" in helper
    assert spawned and spawned[0][0][0] == "powershell.exe"


def test_source_venv_update_uses_release_tag_and_records_install_channel(tmp_path, monkeypatch):
    root = tmp_path / "axiom"
    root.mkdir()
    python = root / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    monkeypatch.setattr(updater.sys, "executable", str(python))
    commands = []
    monkeypatch.setattr(
        updater.subprocess,
        "run",
        lambda command, **kwargs: commands.append(command) or SimpleNamespace(returncode=0),
    )

    result = updater._install_source_venv("0.4.0-beta.1", {
        "channel": "python_venv_source",
        "install_root": str(root),
    })

    assert commands[0][-1] == "git+https://github.com/manit6752025/AXIOM-AI.git@v0.4.0-beta.1"
    assert result["distribution"] == "python_venv_source"
    marker = json.loads((root / updater.INSTALLER_MARKER).read_text(encoding="utf-8"))
    assert marker["channel"] == "python_venv_source"
    assert marker["release_tag"] == "v0.4.0-beta.1"


def test_update_status_exposes_install_channel_without_local_paths(monkeypatch):
    monkeypatch.setattr(
        updater,
        "detect_installation",
        lambda: {
            "channel": "linux_onedir",
            "release_tag": "v0.3.0-beta.8",
            "source_ref": "v0.3.0-beta.8",
            "label": "Linux standalone bundle",
            "update_supported": True,
            "install_root": "/private/home/axiom",
            "detection": "installer_marker",
            "marker_path": "/private/home/axiom/.axiom-install.json",
        },
    )
    monkeypatch.setattr(
        updater,
        "check_for_update",
        lambda version, channel: {
            "channel": channel,
            "current_version": version,
            "latest_version": "0.4.0-beta.1",
            "update_available": True,
            "release": {"tag_name": "v0.4.0-beta.1"},
        },
    )
    status = updater.get_update_status("0.3.0-beta.8", "beta")
    assert status["update_method"] == "linux_onedir"
    assert status["installation"]["update_supported"] is True
    assert "/private/home" not in json.dumps(status)




def test_update_dispatcher_carries_selected_channel_into_installer_metadata(monkeypatch):
    captured = []
    monkeypatch.setattr(
        updater,
        "_install_windows_executable",
        lambda version, installation: captured.append((version, installation.copy())) or {
            "installed_version": version,
            "distribution": "windows_exe",
        },
    )
    result = updater.download_and_install_for_installation(
        "0.4.0",
        {
            "channel": "windows_exe",
            "install_root": "C:/AXIOM",
            "release_channel": "beta",
        },
        release_channel="stable",
    )
    assert result["distribution"] == "windows_exe"
    assert captured[0][1]["release_channel"] == "stable"




def test_update_cli_check_uses_detected_channel_without_installing(monkeypatch):
    from typer.testing import CliRunner

    from axiom.cli.main import app

    captured = []
    monkeypatch.setattr(
        updater,
        "get_update_status",
        lambda version, channel=None: captured.append((version, channel)) or {
            "channel": "stable",
            "current_version": "0.3.0",
            "latest_version": "0.4.0",
            "update_available": True,
            "release": {"tag_name": "v0.4.0", "name": "AXIOM 0.4.0", "html_url": "https://example.invalid"},
            "installation": {
                "channel": "python_environment",
                "label": "Python package environment",
                "release_tag": "0.3.0",
                "release_channel": "stable",
                "update_supported": True,
                "detection": "active_python_interpreter",
            },
            "update_method": "python_environment",
        },
    )
    monkeypatch.setattr(
        updater,
        "download_and_install_for_installation",
        lambda *args, **kwargs: pytest.fail("check-only must never install"),
    )

    result = CliRunner().invoke(app, ["update", "--check"])
    assert result.exit_code == 0, result.output
    assert captured[0][1] is None
    assert "stable" in result.output.lower()
    assert "Update available" in result.output
    assert "Check complete" in result.output


def test_update_cli_auto_passes_detected_channel_to_dispatcher(monkeypatch):
    from typer.testing import CliRunner

    from axiom.cli.main import app

    monkeypatch.setattr(
        updater,
        "get_update_status",
        lambda version, channel=None: {
            "channel": "stable",
            "current_version": "0.3.0",
            "latest_version": "0.4.0",
            "update_available": True,
            "release": {"tag_name": "v0.4.0"},
            "installation": {
                "channel": "windows_exe",
                "label": "Windows standalone executable",
                "release_tag": "v0.3.0",
                "release_channel": "stable",
                "update_supported": True,
                "detection": "installer_marker",
            },
            "update_method": "windows_exe",
        },
    )
    calls = []
    monkeypatch.setattr(
        updater,
        "download_and_install_for_installation",
        lambda version, installation=None, *, release_channel=None: calls.append(
            (version, release_channel)
        ) or {
            "installed_version": version,
            "distribution": "windows_exe",
            "user_data_preserved": True,
            "restart_required": True,
            "activation": "scheduled_after_process_exit",
        },
    )

    result = CliRunner().invoke(app, ["update", "--auto"])
    assert result.exit_code == 0, result.output
    assert calls == [("0.4.0", "stable")]
    assert "scheduled" in result.output.lower() or "staged" in result.output.lower()


def test_update_cli_refuses_automatic_source_checkout_mutation(monkeypatch):
    from typer.testing import CliRunner

    from axiom.cli.main import app

    monkeypatch.setattr(
        updater,
        "get_update_status",
        lambda version, channel=None: {
            "channel": "beta",
            "current_version": "0.3.0-beta.8",
            "latest_version": "0.4.0-beta.1",
            "update_available": True,
            "release": {"tag_name": "v0.4.0-beta.1"},
            "installation": {
                "channel": "source_checkout",
                "label": "Pinned or local source checkout",
                "release_tag": "v0.3.0-beta.8",
                "release_channel": "beta",
                "update_supported": False,
                "detection": "installer_marker",
            },
            "update_method": "source_checkout",
            "update_note": "Update the checkout with Git; local modifications are preserved.",
        },
    )
    monkeypatch.setattr(
        updater,
        "download_and_install_for_installation",
        lambda *args, **kwargs: pytest.fail("source checkouts must not be overwritten"),
    )
    result = CliRunner().invoke(app, ["update", "--auto"])
    assert result.exit_code != 0
    assert "local modifications" in result.output




def _macos_release_archive(binary: bytes) -> bytes:
    stream = io.BytesIO()
    checksum = hashlib.sha256(binary).hexdigest().encode("ascii") + b"  axiom\n"
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, payload, mode in (
            ("axiom", binary, 0o755),
            ("axiom.sha256", checksum, 0o644),
            ("README-macos.txt", b"AXIOM macOS release\n", 0o644),
            ("install-axiom.command", b"#!/bin/bash\n", 0o755),
        ):
            info = tarfile.TarInfo(name)
            info.mode = mode
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return stream.getvalue()


def test_appimage_detection_uses_the_launched_image_and_private_marker(tmp_path, monkeypatch):
    root = tmp_path / "portable"
    root.mkdir()
    image = root / "AXIOM-v0.3.0-beta.8-linux-x64.AppImage"
    image.write_bytes(b"appimage")
    image.chmod(0o755)
    marker = root / f".{image.name}.axiom-install.json"
    marker.write_text(json.dumps({
        "schema_version": 1,
        "channel": "linux_appimage",
        "release_tag": "v0.3.0-beta.8",
        "source_ref": "v0.3.0-beta.8",
        "release_channel": "beta",
        "application_name": image.name,
    }), encoding="utf-8")
    monkeypatch.setenv("APPIMAGE", str(image))

    detected = updater.detect_installation()

    assert detected["channel"] == "linux_appimage"
    assert detected["application_name"] == image.name
    assert detected["release_tag"] == "v0.3.0-beta.8"
    assert detected["update_supported"] is True
    assert "install_root" not in updater.public_installation_info(detected)


def test_appimage_update_replaces_only_launched_file_and_records_channel(tmp_path, monkeypatch):
    root = tmp_path / "portable"
    root.mkdir()
    image = root / "AXIOM-v0.3.0-beta.8-linux-x64.AppImage"
    image.write_bytes(b"old-appimage")
    image.chmod(0o755)
    payload = b"new-verified-appimage"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(updater, "_release_asset_bytes", lambda *args, **kwargs: (payload, digest))
    installation = {
        "channel": "linux_appimage",
        "install_root": str(root),
        "executable_path": str(image),
        "application_name": image.name,
        "marker_path": str(root / f".{image.name}.axiom-install.json"),
        "release_channel": "beta",
    }

    result = updater._install_appimage("0.4.0-beta.1", installation)

    assert result["distribution"] == "linux_appimage"
    assert result["verified_sha256"] == digest
    assert image.read_bytes() == payload
    marker = json.loads((root / f".{image.name}.axiom-install.json").read_text(encoding="utf-8"))
    assert marker["release_tag"] == "v0.4.0-beta.1"
    assert marker["application_name"] == image.name


def test_linux_singlefile_update_switches_release_directory_atomically(tmp_path, monkeypatch):
    root = tmp_path / "install"
    releases = root / "releases"
    previous = releases / "v0.3.0-beta.8"
    previous.mkdir(parents=True)
    old_binary = previous / "axiom"
    old_binary.write_bytes(b"old-elf")
    old_binary.chmod(0o755)
    (root / "current").symlink_to(previous, target_is_directory=True)
    payload = b"new-elf-binary"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(updater, "_release_asset_bytes", lambda *args, **kwargs: (payload, digest))

    result = updater._install_linux_singlefile("0.4.0-beta.1", {
        "channel": "linux_singlefile",
        "install_root": str(root),
        "release_channel": "beta",
    })

    active = releases / "v0.4.0-beta.1"
    assert result["distribution"] == "linux_singlefile"
    assert result["activation"] == "atomic_symlink_swap"
    assert (root / "current").resolve() == active
    assert ((root / "current") / "axiom").read_bytes() == payload
    assert old_binary.read_bytes() == b"old-elf"
    marker = json.loads((root / updater.INSTALLER_MARKER).read_text(encoding="utf-8"))
    assert marker["channel"] == "linux_singlefile"


def test_macos_binary_update_verifies_tar_and_embedded_executable_digest(tmp_path, monkeypatch):
    root = tmp_path / "macos"
    root.mkdir()
    executable = root / "axiom"
    executable.write_bytes(b"old-macos-binary")
    executable.chmod(0o755)
    binary = b"new-macos-binary"
    archive = _macos_release_archive(binary)
    digest = hashlib.sha256(archive).hexdigest()
    monkeypatch.setattr(updater.sys, "platform", "darwin")
    monkeypatch.setattr(updater.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(updater, "_release_asset_bytes", lambda *args, **kwargs: (archive, digest))

    result = updater._install_macos_binary("0.4.0-beta.1", {
        "channel": "macos_binary",
        "install_root": str(root),
        "release_channel": "beta",
    })

    assert result["distribution"] == "macos_binary"
    assert result["verified_sha256"] == digest
    assert executable.read_bytes() == binary
    marker = json.loads((root / updater.INSTALLER_MARKER).read_text(encoding="utf-8"))
    assert marker["channel"] == "macos_binary"
    assert marker["release_tag"] == "v0.4.0-beta.1"


def test_macos_binary_update_rejects_tampered_embedded_checksum(tmp_path, monkeypatch):
    root = tmp_path / "macos"
    root.mkdir()
    executable = root / "axiom"
    executable.write_bytes(b"old-macos-binary")
    executable.chmod(0o755)
    archive_stream = io.BytesIO()
    with tarfile.open(fileobj=archive_stream, mode="w:gz") as archive:
        for name, payload, mode in (
            ("axiom", b"new-binary", 0o755),
            ("axiom.sha256", b"0" * 64 + b"  axiom\n", 0o644),
            ("README-macos.txt", b"README\n", 0o644),
            ("install-axiom.command", b"#!/bin/bash\n", 0o755),
        ):
            info = tarfile.TarInfo(name)
            info.mode = mode
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    archive = archive_stream.getvalue()
    monkeypatch.setattr(updater.sys, "platform", "darwin")
    monkeypatch.setattr(updater.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(updater, "_release_asset_bytes", lambda *args, **kwargs: (archive, hashlib.sha256(archive).hexdigest()))

    with pytest.raises(updater.UpdateError, match="embedded.*SHA-256"):
        updater._install_macos_binary("0.4.0", {
            "channel": "macos_binary",
            "install_root": str(root),
        })
    assert executable.read_bytes() == b"old-macos-binary"


def test_deb_marker_is_detected_as_package_managed_and_not_auto_updated(tmp_path, monkeypatch):
    root = tmp_path / "usr" / "lib" / "axiom-ai"
    root.mkdir(parents=True)
    executable = root / "AXIOM"
    executable.write_bytes(b"debian-binary")
    executable.chmod(0o755)
    (root / updater.INSTALLER_MARKER).write_text(json.dumps({
        "schema_version": 1,
        "channel": "linux_deb",
        "release_tag": "v0.3.0-beta.8",
        "source_ref": "v0.3.0-beta.8",
        "release_channel": "beta",
    }), encoding="utf-8")
    monkeypatch.setattr(updater.sys, "argv", [str(executable)])
    monkeypatch.setattr(updater.sys, "executable", str(executable))
    monkeypatch.setattr(updater.sys, "prefix", str(tmp_path / "system"))
    monkeypatch.setattr(updater.sys, "base_prefix", str(tmp_path / "system"))
    monkeypatch.setattr(updater.sys, "platform", "linux")

    detected = updater.detect_installation()

    assert detected["channel"] == "linux_deb"
    assert detected["update_supported"] is False
    status = updater.public_installation_info(detected)
    assert status["label"] == "Debian/Ubuntu package (.deb)"


