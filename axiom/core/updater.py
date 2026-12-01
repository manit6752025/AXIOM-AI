"""Safe AXIOM release discovery and Python-wheel self-updates.

Only the application distribution is replaced. User workspaces, models, browser
storage and AXIOM configuration live outside the wheel and are never opened here.
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import uuid
import zipfile
from email.parser import BytesParser
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

GITHUB_RELEASES_URL = "https://api.github.com/repos/manit6752025/AXIOM-AI/releases?per_page=30"
PYPI_JSON_URL = "https://pypi.org/pypi/axiom-all/{version}/json"
PACKAGE_NAME = "axiom-all"
MAX_WHEEL_BYTES = 150 * 1024 * 1024
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\."
    r"(?P<patch>0|[1-9][0-9]*)(?:-(?P<pre>[0-9A-Za-z.-]+))?"
    r"(?:\+[0-9A-Za-z.-]+)?$"
)
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")


class UpdateError(RuntimeError):
    """The update cannot be safely checked or installed."""


def _version_key(value: str) -> tuple[Any, ...]:
    if not isinstance(value, str):
        raise UpdateError("Release version is not a string.")
    match = _VERSION_RE.fullmatch(value)
    if not match:
        raise UpdateError(f"Unsupported AXIOM release version: {value!r}.")
    core = tuple(int(match.group(key)) for key in ("major", "minor", "patch"))
    prerelease = match.group("pre")
    if prerelease is None:
        return core, 1, ()
    parts: list[tuple[int, int | str]] = []
    for token in prerelease.split("."):
        if not token:
            raise UpdateError(f"Invalid prerelease identifier in {value!r}.")
        parts.append((0, int(token)) if token.isdigit() else (1, token.lower()))
    return core, 0, tuple(parts)


def compare_versions(left: str, right: str) -> int:
    """Compare AXIOM semantic versions, including numeric prerelease identifiers."""
    a, b = _version_key(left), _version_key(right)
    return (a > b) - (a < b)


def pypi_version_for_release(value: str) -> str:
    """Map an AXIOM release tag to its canonical PEP 440 PyPI version."""
    match = _VERSION_RE.fullmatch(value)
    if not match:
        raise UpdateError(f"Unsupported AXIOM release version: {value!r}.")
    core = ".".join(str(int(match.group(key))) for key in ("major", "minor", "patch"))
    prerelease = match.group("pre")
    if prerelease is None:
        return core
    parsed = re.fullmatch(r"(alpha|a|beta|b|rc)(?:[.-]?)([0-9]+)", prerelease, re.IGNORECASE)
    if parsed is None:
        raise UpdateError(f"Unsupported AXIOM prerelease label for PyPI: {prerelease!r}.")
    label = parsed.group(1).lower()
    label = "a" if label in {"alpha", "a"} else "b" if label in {"beta", "b"} else "rc"
    return f"{core}{label}{int(parsed.group(2))}"


def _read_url(url: str, *, max_bytes: int, timeout: float = 20.0) -> bytes:
    request = Request(
        url,
        headers={
            "Accept": "application/json, application/octet-stream",
            "User-Agent": "AXIOM-CLI-Updater",
        },
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = response.read(max_bytes + 1)
    except HTTPError as exc:
        if exc.code == 404:
            raise UpdateError("The requested AXIOM release/package is not published yet.") from None
        raise UpdateError(f"Update server returned HTTP {exc.code}.") from None
    except (URLError, TimeoutError, OSError) as exc:
        raise UpdateError(f"Could not reach the update server: {exc}.") from None
    if len(payload) > max_bytes:
        raise UpdateError("Update download exceeded the configured size limit.")
    return payload


def fetch_latest_release(channel: str = "beta") -> dict[str, Any] | None:
    """Fetch the highest published, non-draft stable or beta GitHub release."""
    if channel not in {"stable", "beta"}:
        raise ValueError("Update channel must be 'stable' or 'beta'.")
    payload = _read_url(GITHUB_RELEASES_URL, max_bytes=4 * 1024 * 1024)
    try:
        releases = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise UpdateError("GitHub returned invalid release metadata.") from None
    if not isinstance(releases, list):
        raise UpdateError("GitHub returned an unexpected releases response.")
    candidates: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    for release in releases:
        if not isinstance(release, dict) or release.get("draft") is True:
            continue
        if channel == "stable" and release.get("prerelease") is True:
            continue
        tag = release.get("tag_name")
        try:
            key = _version_key(tag)
        except UpdateError:
            continue
        candidates.append((key, release))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def check_for_update(current_version: str, channel: str = "beta") -> dict[str, Any]:
    latest = fetch_latest_release(channel)
    if latest is None:
        return {
            "channel": channel,
            "current_version": current_version,
            "latest_version": None,
            "update_available": False,
            "release": None,
        }
    latest_version = latest["tag_name"].removeprefix("v")
    available = compare_versions(latest_version, current_version) > 0
    return {
        "channel": channel,
        "current_version": current_version,
        "latest_version": latest_version,
        "update_available": available,
        "release": {
            "tag_name": latest["tag_name"],
            "name": latest.get("name") or latest["tag_name"],
            "html_url": latest.get("html_url"),
            "published_at": latest.get("published_at"),
            "prerelease": latest.get("prerelease") is True,
        },
    }


def _validate_wheel(payload: bytes, expected_version: str) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            if archive.testzip() is not None:
                raise UpdateError("Downloaded wheel failed ZIP integrity validation.")
            names = archive.namelist()
            metadata_name = next(
                (name for name in names if name.endswith(".dist-info/METADATA")),
                None,
            )
            if metadata_name is None:
                raise UpdateError("Downloaded wheel is missing package metadata.")
            metadata = BytesParser().parsebytes(archive.read(metadata_name))
    except (zipfile.BadZipFile, OSError, KeyError):
        raise UpdateError("Downloaded AXIOM wheel is not a valid Python wheel.") from None
    package_name = (metadata.get("Name") or "").lower().replace("_", "-")
    if package_name != PACKAGE_NAME or metadata.get("Version") != expected_version:
        raise UpdateError("Wheel metadata does not match the requested AXIOM package/version.")
    if "axiom/webui/index.html" not in names:
        raise UpdateError("Wheel is missing the bundled AXIOM Control Center.")


def _wheel_for_version(version: str) -> tuple[bytes, str]:
    pypi_version = pypi_version_for_release(version)
    url = PYPI_JSON_URL.format(version=quote(pypi_version, safe=""))
    payload = _read_url(url, max_bytes=4 * 1024 * 1024)
    try:
        document = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise UpdateError("PyPI returned invalid package metadata.") from None
    info = document.get("info") if isinstance(document, dict) else None
    normalized_name = str(info.get("name", "")).lower().replace("_", "-") if isinstance(info, dict) else ""
    if not isinstance(info, dict) or normalized_name != PACKAGE_NAME or info.get("version") != pypi_version:
        raise UpdateError("PyPI package identity/version does not match the normalized GitHub release tag.")
    distributions = document.get("urls")
    if not isinstance(distributions, list):
        raise UpdateError("PyPI did not publish a wheel for this release.")
    wheels = [
        item for item in distributions
        if isinstance(item, dict)
        and item.get("packagetype") == "bdist_wheel"
        and isinstance(item.get("url"), str)
        and isinstance(item.get("digests"), dict)
        and isinstance(item["digests"].get("sha256"), str)
        and _SHA256_RE.fullmatch(item["digests"]["sha256"])
        and item.get("yanked") is not True
    ]
    if not wheels:
        raise UpdateError("No non-yanked, SHA-256-verifiable Python wheel is published for this release.")
    wheel = next((item for item in wheels if item.get("filename", "").endswith("py3-none-any.whl")), wheels[0])
    download_url = wheel["url"]
    parsed_url = urlsplit(download_url)
    if parsed_url.scheme != "https" or parsed_url.hostname != "files.pythonhosted.org" or parsed_url.username or parsed_url.password:
        raise UpdateError("PyPI supplied a wheel URL outside the trusted HTTPS package-file host.")
    wheel_bytes = _read_url(download_url, max_bytes=MAX_WHEEL_BYTES, timeout=60.0)
    actual = hashlib.sha256(wheel_bytes).hexdigest()
    if not hmac.compare_digest(actual, wheel["digests"]["sha256"]):
        raise UpdateError("Downloaded AXIOM wheel failed its PyPI SHA-256 verification.")
    _validate_wheel(wheel_bytes, pypi_version)
    return wheel_bytes, str(wheel.get("filename") or f"axiom_all-{version}-py3-none-any.whl")


def download_and_install(version: str) -> dict[str, Any]:
    """Verify and install one exact PyPI wheel using the active Python interpreter."""
    _version_key(version)
    wheel_bytes, filename = _wheel_for_version(version)
    with tempfile.TemporaryDirectory(prefix="axiom-update-") as temporary:
        wheel_path = Path(temporary) / Path(filename).name
        wheel_path.write_bytes(wheel_bytes)
        from axiom.core.artifact_security import inspect_release_artifact

        inspection = inspect_release_artifact(wheel_path)
        if inspection.get("artifact", {}).get("format") != "wheel" or inspection.get("status") != "pass":
            summary = inspection.get("summary", {})
            raise UpdateError(
                "Downloaded AXIOM wheel failed full RECORD/archive inspection "
                f"(failed checks: {summary.get('failed', 'unknown')}; warnings: {summary.get('warnings', 'unknown')})."
            )
        command = [
            sys.executable, "-m", "pip", "install", "--upgrade", "--no-input",
            "--disable-pip-version-check", str(wheel_path),
        ]
        try:
            completed = subprocess.run(command, check=False, timeout=600)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise UpdateError(f"Could not run pip to install the verified AXIOM wheel: {exc}.") from None
        if completed.returncode != 0:
            raise UpdateError(
                f"pip could not install AXIOM v{version} (exit code {completed.returncode}). "
                "No AXIOM workspace, model, account, or browser data was changed."
            )
    return {
        "installed_version": version,
        "distribution": PACKAGE_NAME,
        "wheel": filename,
        "verified_sha256": hashlib.sha256(wheel_bytes).hexdigest(),
        "user_data_preserved": True,
        "restart_required": True,
    }


INSTALLER_MARKER = ".axiom-install.json"
MAX_RELEASE_ASSET_BYTES = 1024 * 1024 * 1024
MAX_RELEASE_ARCHIVE_MEMBERS = 30_000
MAX_RELEASE_UNPACKED_BYTES = 8 * 1024 * 1024 * 1024
_INSTALL_CHANNELS = {
    "linux_onedir": "Linux standalone bundle",
    "linux_singlefile": "Linux standalone executable",
    "linux_appimage": "Linux AppImage",
    "linux_deb": "Debian/Ubuntu package (.deb)",
    "windows_exe": "Windows standalone executable",
    "windows_msi": "Windows Installer (MSI)",
    "macos_binary": "macOS standalone CLI",
    "python_venv_source": "Python virtual environment (release source)",
    "python_environment": "Python package environment",
    "source_checkout": "Pinned or local source checkout",
    "unknown": "Unrecognised installation",
}
_INSTALL_TAG_RE = re.compile(r"^v?\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$")
_SOURCE_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,159}$")


def _read_install_marker(marker: Path) -> dict[str, Any] | None:
    """Read a small, regular, non-symlink installer marker from a trusted app path."""
    try:
        info = marker.lstat()
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode) or info.st_size > 16 * 1024:
            return None
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError):
        return None
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        return None
    channel = payload.get("channel")
    if channel not in {
        "linux_onedir", "linux_singlefile", "linux_appimage", "linux_deb", "windows_exe",
        "windows_msi", "macos_binary", "python_venv_source", "source_checkout",
    }:
        return None
    tag = payload.get("release_tag")
    if not isinstance(tag, str) or not _INSTALL_TAG_RE.fullmatch(tag):
        return None
    source_ref = payload.get("source_ref")
    if source_ref is not None and (
        not isinstance(source_ref, str)
        or not _SOURCE_REF_RE.fullmatch(source_ref)
        or ".." in source_ref.split("/")
    ):
        return None
    application_name = payload.get("application_name")
    if application_name is not None and (
        not isinstance(application_name, str)
        or not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", application_name)
        or application_name in {".", ".."}
    ):
        return None
    if channel == "linux_appimage" and application_name is None:
        return None
    release_channel = payload.get("release_channel")
    if release_channel not in {"beta", "stable"}:
        release_channel = "beta" if "-" in tag else "stable"
    return {
        "schema_version": 1,
        "channel": channel,
        "release_tag": tag,
        "source_ref": source_ref,
        "release_channel": release_channel,
        "application_name": application_name,
    }


def _installation_candidates() -> list[Path]:
    candidates: list[Path] = []
    for value in (sys.argv[0] if sys.argv else "", sys.executable, __file__):
        if not value:
            continue
        try:
            path = Path(value).expanduser().resolve(strict=False)
        except (OSError, RuntimeError):
            continue
        candidates.extend((path, *path.parents))
    # Keep the scan narrow: the app executable and its nearby install root are
    # enough, and we never walk arbitrary directories or the current workspace.
    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = os.path.normcase(str(candidate))
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def _installer_marker_matches_root(root: Path, metadata: dict[str, Any]) -> bool:
    """Require marker and executable/venv layout to agree before trusting a channel."""
    channel = metadata.get("channel")
    try:
        if channel == "linux_appimage":
            application_name = metadata.get("application_name")
            if not isinstance(application_name, str):
                return False
            executable = root / application_name
            info = executable.lstat()
            return stat.S_ISREG(info.st_mode) and bool(info.st_mode & 0o111)
        if channel in {"linux_onedir", "linux_singlefile"}:
            releases = root / "releases"
            current = root / "current"
            if releases.is_symlink() or not releases.is_dir() or not current.is_symlink():
                return False
            resolved_releases = releases.resolve(strict=True)
            resolved_current = current.resolve(strict=True)
            executable = resolved_current / ("AXIOM" if channel == "linux_onedir" else "axiom")
            executable_info = executable.lstat()
            return (
                resolved_current.is_dir()
                and resolved_current.parent == resolved_releases
                and stat.S_ISREG(executable_info.st_mode)
                and bool(executable_info.st_mode & 0o111)
            )
        if channel in {"windows_exe", "windows_msi"}:
            executable = root / "AXIOM.exe"
            info = executable.lstat()
            return stat.S_ISREG(info.st_mode) and not stat.S_ISLNK(info.st_mode)
        if channel == "linux_deb":
            executable = root / "AXIOM"
            info = executable.lstat()
            return stat.S_ISREG(info.st_mode) and bool(info.st_mode & 0o111)
        if channel == "macos_binary":
            executable = root / "axiom"
            info = executable.lstat()
            return stat.S_ISREG(info.st_mode) and bool(info.st_mode & 0o111)
        if channel in {"python_venv_source", "source_checkout"}:
            venv = root / "venv"
            if venv.is_symlink() or not venv.is_dir():
                return False
            prefix = Path(sys.prefix).resolve(strict=False)
            resolved_venv = venv.resolve(strict=True)
            return prefix == resolved_venv or prefix.is_relative_to(resolved_venv)
    except (OSError, RuntimeError):
        return False
    return False

def _detect_appimage_installation() -> dict[str, Any] | None:
    """Detect the exact AppImage file launched by the AppImage runtime."""
    raw_path = os.environ.get("APPIMAGE")
    if not raw_path:
        return None
    try:
        candidate = Path(raw_path).expanduser()
        info = candidate.lstat()
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            return None
        executable = candidate.resolve(strict=True)
        root = executable.parent
        if root.is_symlink() or not root.is_dir():
            return None
    except (OSError, RuntimeError):
        return None

    marker_name = f".{executable.name}.axiom-install.json"
    marker = root / marker_name
    metadata = _read_install_marker(marker)
    if metadata is not None and (
        metadata.get("channel") != "linux_appimage"
        or metadata.get("application_name") != executable.name
        or not _installer_marker_matches_root(root, metadata)
    ):
        metadata = None

    release_tag = metadata.get("release_tag") if metadata else None
    if release_tag is None:
        prefix = "AXIOM-"
        suffix = "-linux-x64.AppImage"
        if executable.name.startswith(prefix) and executable.name.endswith(suffix):
            candidate_tag = executable.name[len(prefix):-len(suffix)]
            if _INSTALL_TAG_RE.fullmatch(candidate_tag):
                release_tag = candidate_tag
    release_channel = (
        metadata.get("release_channel")
        if metadata
        else ("beta" if release_tag and "-" in release_tag else "stable" if release_tag else None)
    )
    writable = os.access(root, os.W_OK) and os.access(executable, os.W_OK)
    return {
        "schema_version": 1,
        "channel": "linux_appimage",
        "release_tag": release_tag,
        "source_ref": metadata.get("source_ref") if metadata else release_tag,
        "release_channel": release_channel,
        "application_name": executable.name,
        "label": _INSTALL_CHANNELS["linux_appimage"],
        "update_supported": writable,
        "install_root": str(root),
        "executable_path": str(executable),
        "marker_path": str(marker),
        "detection": "appimage_environment",
        "update_note": None if writable else "The AppImage directory is not writable by the current user.",
    }


def detect_installation() -> dict[str, Any]:
    """Identify the install channel without reading workspace or model data."""
    appimage_installation = _detect_appimage_installation()
    if appimage_installation is not None:
        return appimage_installation
    candidates = _installation_candidates()
    for candidate in candidates:
        marker = candidate / INSTALLER_MARKER
        metadata = _read_install_marker(marker)
        if metadata is not None and _installer_marker_matches_root(candidate, metadata):
            channel = metadata["channel"]
            return {
                **metadata,
                "label": _INSTALL_CHANNELS[channel],
                "update_supported": channel not in {"source_checkout", "linux_deb", "windows_msi"},
                "install_root": str(candidate),
                "marker_path": str(marker),
                "detection": "installer_marker",
            }

    executable = Path(sys.argv[0]).expanduser() if sys.argv and sys.argv[0] else Path(sys.executable)
    try:
        resolved_executable = executable.resolve(strict=False)
    except (OSError, RuntimeError):
        resolved_executable = executable
    for parent in resolved_executable.parents:
        if parent.name == "AXIOM" and parent.parent.parent.name == "releases":
            install_root = parent.parent.parent.parent
            tag = parent.parent.name
            if _INSTALL_TAG_RE.fullmatch(tag):
                channel = "linux_onedir"
                return {
                    "schema_version": 1,
                    "channel": channel,
                    "release_tag": tag,
                    "source_ref": tag,
                    "release_channel": "beta" if "-" in tag else "stable",
                    "label": _INSTALL_CHANNELS[channel],
                    "update_supported": True,
                    "install_root": str(install_root),
                    "marker_path": str(install_root / INSTALLER_MARKER),
                    "detection": "versioned_release_layout",
                }
    if resolved_executable.name.casefold() == "axiom.exe" and sys.platform == "win32":
        channel = "windows_exe"
        return {
            "schema_version": 1,
            "channel": channel,
            "release_tag": None,
            "source_ref": None,
            "label": _INSTALL_CHANNELS[channel],
            "update_supported": True,
            "install_root": str(resolved_executable.parent),
            "marker_path": str(resolved_executable.parent / INSTALLER_MARKER),
            "detection": "windows_executable_layout",
        }

    if sys.prefix != getattr(sys, "base_prefix", sys.prefix):
        prefix = Path(sys.prefix).resolve(strict=False)
        if prefix.name.casefold() == "venv" and prefix.parent.name.casefold() in {"axiom", "axiom-ai"}:
            channel = "python_venv_source"
            return {
                "schema_version": 1,
                "channel": channel,
                "release_tag": None,
                "source_ref": None,
                "release_channel": None,
                "label": _INSTALL_CHANNELS[channel],
                "update_supported": True,
                "install_root": str(prefix.parent),
                "marker_path": str(prefix.parent / INSTALLER_MARKER),
                "detection": "legacy_source_venv_layout",
            }

    # A source checkout is intentionally not mutated by the self-updater.
    for candidate in candidates:
        if (candidate / ".git").exists() and (candidate / "pyproject.toml").is_file():
            return {
                "schema_version": 1,
                "channel": "source_checkout",
                "release_tag": None,
                "source_ref": None,
                "label": _INSTALL_CHANNELS["source_checkout"],
                "update_supported": False,
                "install_root": str(candidate),
                "marker_path": None,
                "detection": "git_checkout",
            }

    channel = "python_environment"
    return {
        "schema_version": 1,
        "channel": channel,
        "release_tag": None,
        "source_ref": None,
        "label": _INSTALL_CHANNELS[channel],
        "update_supported": True,
        "install_root": None,
        "marker_path": None,
        "detection": "active_python_interpreter",
    }


def public_installation_info(installation: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return safe installation metadata without exposing local filesystem paths."""
    detected = installation if installation is not None else detect_installation()
    channel = detected.get("channel", "unknown")
    return {
        "channel": channel if channel in _INSTALL_CHANNELS else "unknown",
        "label": _INSTALL_CHANNELS.get(channel, _INSTALL_CHANNELS["unknown"]),
        "release_tag": detected.get("release_tag"),
        "source_ref": detected.get("source_ref"),
        "release_channel": detected.get("release_channel"),
        "update_supported": detected.get("update_supported") is True,
        "detection": detected.get("detection", "unknown"),
    }


def get_update_status(current_version: str, channel: str | None = None) -> dict[str, Any]:
    """Combine release discovery with the detected installation/update strategy."""
    installation = detect_installation()
    selected_channel = channel or installation.get("release_channel") or "beta"
    result = check_for_update(current_version, channel=selected_channel)
    result["installation"] = public_installation_info(installation)
    result["update_method"] = installation["channel"]
    if result.get("update_available") and not installation.get("update_supported"):
        notes = {
            "source_checkout": (
                "This installation is a source checkout. Update it with Git in the checkout; "
                "AXIOM will not overwrite uncommitted source files."
            ),
            "linux_deb": (
                "This AXIOM installation is owned by the Debian package manager. Update it "
                "with the package manager or install the matching verified .deb; AXIOM will "
                "not overwrite files managed by dpkg."
            ),
            "windows_msi": (
                "This AXIOM installation is owned by Windows Installer. Update or reinstall "
                "the matching AXIOM MSI; the self-updater will not replace MSI-managed files."
            ),
        }
        result["update_note"] = (
            notes.get(installation["channel"])
            or installation.get("update_note")
            or "The detected installation is managed outside AXIOM. Use its original installer to update safely."
        )
    return result


def _fetch_release_by_tag(tag: str) -> dict[str, Any]:
    if not isinstance(tag, str) or not _INSTALL_TAG_RE.fullmatch(tag):
        raise UpdateError("Invalid AXIOM release tag.")
    url = f"https://api.github.com/repos/manit6752025/AXIOM-AI/releases/tags/{quote(tag, safe='')}"
    payload = _read_url(url, max_bytes=4 * 1024 * 1024)
    try:
        result = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise UpdateError("GitHub returned invalid release metadata.") from None
    if not isinstance(result, dict) or result.get("draft") is True:
        raise UpdateError("The requested AXIOM release is not published.")
    return result


def _release_asset_bytes(tag: str, asset_name: str, *, max_bytes: int) -> tuple[bytes, str]:
    release = _fetch_release_by_tag(tag)
    assets = release.get("assets")
    if not isinstance(assets, list) or not any(
        isinstance(asset, dict) and asset.get("name") == asset_name
        for asset in assets
    ):
        raise UpdateError(f"AXIOM release {tag} does not contain the expected {asset_name} asset.")
    base = f"https://github.com/manit6752025/AXIOM-AI/releases/download/{quote(tag, safe='')}"
    sums = _read_url(f"{base}/SHA256SUMS", max_bytes=4 * 1024 * 1024)
    try:
        sums_text = sums.decode("utf-8")
    except UnicodeDecodeError:
        raise UpdateError("Release SHA256SUMS is not UTF-8 text.") from None
    match = re.search(
        rf"^([a-fA-F0-9]{{64}})[ \t]+\*?{re.escape(asset_name)}[ \t]*$",
        sums_text,
        re.MULTILINE,
    )
    if match is None:
        raise UpdateError(f"Release SHA256SUMS does not contain a valid checksum for {asset_name}.")
    payload = _read_url(f"{base}/{quote(asset_name, safe='')}", max_bytes=max_bytes, timeout=120.0)
    actual = hashlib.sha256(payload).hexdigest()
    if not hmac.compare_digest(actual, match.group(1).lower()):
        raise UpdateError(f"Downloaded release asset failed SHA-256 verification: {asset_name}.")
    return payload, actual


def _write_install_marker(
    root: Path,
    *,
    channel: str,
    tag: str,
    source_ref: str | None = None,
    release_channel: str | None = None,
    marker_name: str = INSTALLER_MARKER,
    application_name: str | None = None,
) -> None:
    if channel not in {
        "linux_onedir", "linux_singlefile", "linux_appimage", "windows_exe",
        "windows_msi", "linux_deb", "macos_binary", "python_venv_source",
    } or not _INSTALL_TAG_RE.fullmatch(tag):
        raise UpdateError("Refusing to write invalid installer metadata.")
    if source_ref is not None and (
        not _SOURCE_REF_RE.fullmatch(source_ref) or ".." in source_ref.split("/")
    ):
        raise UpdateError("Refusing to write an unsafe source reference.")
    if release_channel is not None and release_channel not in {"beta", "stable"}:
        raise UpdateError("Refusing to write an invalid AXIOM release channel.")
    if (
        not isinstance(marker_name, str)
        or marker_name in {"", ".", ".."}
        or Path(marker_name).name != marker_name
        or not re.fullmatch(r"[A-Za-z0-9._-]{1,180}", marker_name)
    ):
        raise UpdateError("Refusing to write an unsafe installer marker name.")
    if application_name is not None and (
        not isinstance(application_name, str)
        or not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", application_name)
        or application_name in {".", ".."}
    ):
        raise UpdateError("Refusing to write an unsafe application filename.")
    if channel == "linux_appimage" and application_name is None:
        raise UpdateError("AppImage installer metadata requires the application filename.")
    marker = root / marker_name
    if marker.is_symlink():
        raise UpdateError("Refusing to replace a symbolic-link installer marker.")
    payload = {
        "schema_version": 1,
        "channel": channel,
        "release_tag": tag,
        "source_ref": source_ref or tag,
        "release_channel": release_channel or ("beta" if "-" in tag else "stable"),
    }
    if application_name is not None:
        payload["application_name"] = application_name
    temporary = root / f".{INSTALLER_MARKER}.{uuid.uuid4().hex}.tmp"
    try:
        root.mkdir(parents=True, exist_ok=True)
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, marker)
    except OSError as exc:
        raise UpdateError(f"Could not record the AXIOM install channel safely: {exc}.") from None
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def _replace_single_binary(
    destination: Path,
    payload: bytes,
    *,
    digest: str,
    channel: str,
    tag: str,
    release_channel: str | None,
    marker_name: str = INSTALLER_MARKER,
    application_name: str | None = None,
) -> dict[str, Any]:
    """Atomically replace one standalone executable and roll back marker failures."""
    try:
        parent = destination.parent.resolve(strict=True)
        destination_info = destination.lstat()
        if (
            destination.parent.is_symlink()
            or not stat.S_ISREG(destination_info.st_mode)
            or stat.S_ISLNK(destination_info.st_mode)
            or not destination_info.st_mode & 0o111
            or not os.access(parent, os.W_OK)
        ):
            raise UpdateError("The managed application binary is not a writable regular executable.")
    except (OSError, RuntimeError):
        raise UpdateError("The managed application binary or its parent directory could not be verified.") from None
    mode = stat.S_IMODE(destination_info.st_mode) | stat.S_IXUSR
    stage = parent / f".{destination.name}.new-{uuid.uuid4().hex}"
    backup = parent / f".{destination.name}.previous-{uuid.uuid4().hex}"
    activated = False
    preserve_backup = False
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(stage, flags, 0o700)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(stage, mode)
        os.replace(destination, backup)
        os.replace(stage, destination)
        activated = True
        _write_install_marker(
            parent,
            channel=channel,
            tag=tag,
            source_ref=tag,
            release_channel=release_channel,
            marker_name=marker_name,
            application_name=application_name,
        )
    except (OSError, UpdateError) as exc:
        try:
            if activated and (destination.exists() or destination.is_symlink()):
                destination.unlink()
            if backup.exists() or backup.is_symlink():
                os.replace(backup, destination)
        except OSError:
            preserve_backup = True
            raise UpdateError(
                "The replacement binary was staged but rollback failed. The previous executable backup was preserved; inspect the installation directory before retrying."
            ) from None
        if isinstance(exc, UpdateError):
            raise
        raise UpdateError(f"Could not activate the verified {channel} application update: {exc}.") from None
    finally:
        for temporary in (stage, backup):
            if temporary == backup and preserve_backup:
                continue
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
    return {
        "installed_version": tag.removeprefix("v"),
        "distribution": channel,
        "verified_sha256": digest,
        "user_data_preserved": True,
        "restart_required": True,
        "activation": "atomic_file_swap",
    }


def _install_linux_singlefile(version: str, installation: dict[str, Any]) -> dict[str, Any]:
    """Update the versioned .elf companion installation without touching user data."""
    tag = version if version.startswith("v") else f"v{version}"
    root_value = installation.get("install_root")
    if not isinstance(root_value, str) or not root_value:
        raise UpdateError("Could not locate the managed AXIOM Linux single-file installation.")
    root = Path(root_value)
    if root.is_symlink() or not root.is_dir():
        raise UpdateError("The managed AXIOM installation directory is not a safe directory.")
    releases = root / "releases"
    if releases.is_symlink() or not releases.is_dir():
        raise UpdateError("The managed AXIOM releases directory is not a safe directory.")
    current = root / "current"
    previous_target: str | None = None
    if current.is_symlink():
        try:
            resolved_current = current.resolve(strict=True)
            if not resolved_current.is_dir() or resolved_current.parent != releases.resolve(strict=True):
                raise UpdateError("The managed AXIOM current symlink must target a version directory inside releases.")
            previous_target = os.readlink(current)
        except UpdateError:
            raise
        except (OSError, RuntimeError):
            raise UpdateError("The managed AXIOM current symlink does not resolve to a valid release directory.") from None
    elif current.exists():
        raise UpdateError("The managed AXIOM current path is not a symbolic link; refusing to replace it.")
    new_release = releases / tag
    if new_release.exists() or new_release.is_symlink():
        raise UpdateError(f"AXIOM release directory already exists: {tag}. Remove it manually before retrying.")
    asset_name = f"AXIOM-{tag}-linux-x64.elf"
    payload, digest = _release_asset_bytes(tag, asset_name, max_bytes=MAX_RELEASE_ASSET_BYTES)
    staging = Path(tempfile.mkdtemp(prefix=".axiom-update-", dir=root))
    activated = False
    try:
        staged_release = staging / "release"
        staged_release.mkdir()
        executable = staged_release / "axiom"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(executable, flags, 0o755)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(executable, 0o755)
        os.replace(staged_release, new_release)
        next_link = root / f".current-{uuid.uuid4().hex}"
        try:
            os.symlink(str(new_release), next_link, target_is_directory=True)
            os.replace(next_link, current)
            activated = True
        finally:
            next_link.unlink(missing_ok=True)
        _write_install_marker(
            root,
            channel="linux_singlefile",
            tag=tag,
            source_ref=tag,
            release_channel=installation.get("release_channel"),
        )
    except (OSError, UpdateError) as exc:
        if activated:
            rollback_link = root / f".current-rollback-{uuid.uuid4().hex}"
            try:
                if previous_target is None:
                    current.unlink(missing_ok=True)
                else:
                    os.symlink(previous_target, rollback_link, target_is_directory=True)
                    os.replace(rollback_link, current)
            except OSError:
                raise UpdateError("The new single-file release was staged but rollback failed. Inspect the installation directory before retrying.") from None
            finally:
                rollback_link.unlink(missing_ok=True)
        if new_release.exists() and current.resolve(strict=False) != new_release:
            shutil.rmtree(new_release, ignore_errors=True)
        if isinstance(exc, UpdateError):
            raise
        raise UpdateError(f"Could not activate the verified single-file release: {exc}.") from None
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {
        "installed_version": tag.removeprefix("v"),
        "distribution": "linux_singlefile",
        "verified_sha256": digest,
        "user_data_preserved": True,
        "restart_required": True,
        "activation": "atomic_symlink_swap",
    }

def _install_appimage(version: str, installation: dict[str, Any]) -> dict[str, Any]:
    tag = version if version.startswith("v") else f"v{version}"
    root_value = installation.get("install_root")
    executable_value = installation.get("executable_path")
    if not isinstance(root_value, str) or not isinstance(executable_value, str):
        raise UpdateError("The launched AppImage path could not be identified.")
    root = Path(root_value)
    destination = Path(executable_value)
    if destination.parent.resolve(strict=False) != root.resolve(strict=False) or destination.name != installation.get("application_name"):
        raise UpdateError("The detected AppImage path no longer matches its installation metadata.")
    asset_name = f"AXIOM-{tag}-linux-x64.AppImage"
    payload, digest = _release_asset_bytes(tag, asset_name, max_bytes=MAX_RELEASE_ASSET_BYTES)
    return _replace_single_binary(
        destination,
        payload,
        digest=digest,
        channel="linux_appimage",
        tag=tag,
        release_channel=installation.get("release_channel"),
        marker_name=str(installation.get("marker_path") and Path(installation["marker_path"]).name or f".{destination.name}.axiom-install.json"),
        application_name=destination.name,
    )


def _install_macos_binary(version: str, installation: dict[str, Any]) -> dict[str, Any]:
    if sys.platform != "darwin":
        raise UpdateError("The macOS standalone updater can only run on macOS.")
    tag = version if version.startswith("v") else f"v{version}"
    root_value = installation.get("install_root")
    if not isinstance(root_value, str) or not root_value:
        raise UpdateError("Could not locate the managed macOS AXIOM installation directory.")
    root = Path(root_value)
    destination = root / "axiom"
    machine = platform.machine().casefold()
    architecture = "arm64" if machine in {"arm64", "aarch64"} else "x64" if machine in {"x86_64", "amd64"} else None
    if architecture is None:
        raise UpdateError(f"Unsupported macOS AXIOM architecture: {machine}.")
    asset_name = f"AXIOM-AI-{tag.removeprefix('v')}-macos-{architecture}.tar.gz"
    payload, digest = _release_asset_bytes(tag, asset_name, max_bytes=MAX_RELEASE_ASSET_BYTES)
    binary_payload: bytes | None = None
    binary_digest_manifest: bytes | None = None
    total_bytes = 0
    seen: set[str] = set()
    try:
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
            members = archive.getmembers()
            if len(members) > 32:
                raise UpdateError("The macOS release archive contains too many entries.")
            for member in members:
                name = member.name
                if (
                    not name
                    or name.startswith("/")
                    or "\\" in name
                    or any(part in {"", ".", ".."} for part in name.split("/"))
                    or name not in {"axiom", "axiom.sha256", "README-macos.txt", "install-axiom.command"}
                    or name in seen
                    or not member.isfile()
                    or member.size < 0
                ):
                    raise UpdateError("The macOS release archive contains an unsafe or unexpected entry.")
                seen.add(name)
                total_bytes += member.size
                if total_bytes > MAX_RELEASE_UNPACKED_BYTES:
                    raise UpdateError("The macOS release archive exceeds its unpacked size limit.")
                if name == "axiom":
                    if not member.mode & 0o111:
                        raise UpdateError("The macOS release archive contains a non-executable AXIOM binary.")
                    stream = archive.extractfile(member)
                    if stream is None:
                        raise UpdateError("The macOS release archive contains an unreadable AXIOM binary.")
                    with stream:
                        binary_payload = stream.read(MAX_RELEASE_ASSET_BYTES + 1)
                    if len(binary_payload) > MAX_RELEASE_ASSET_BYTES:
                        raise UpdateError("The macOS AXIOM executable exceeds its size limit.")
                elif name == "axiom.sha256":
                    stream = archive.extractfile(member)
                    if stream is None:
                        raise UpdateError("The macOS release archive contains an unreadable AXIOM checksum.")
                    with stream:
                        binary_digest_manifest = stream.read(4097)
                    if len(binary_digest_manifest) > 4096:
                        raise UpdateError("The macOS AXIOM checksum file exceeds its size limit.")
    except (tarfile.TarError, OSError, EOFError) as exc:
        if isinstance(exc, UpdateError):
            raise
        raise UpdateError(f"The verified macOS release archive could not be inspected: {exc}.") from None
    if binary_payload is None or binary_digest_manifest is None:
        raise UpdateError("The macOS release archive is missing its AXIOM executable or checksum.")
    try:
        checksum_text = binary_digest_manifest.decode("ascii").strip()
    except UnicodeDecodeError:
        raise UpdateError("The macOS AXIOM checksum file is not ASCII.") from None
    checksum_match = re.fullmatch(r"([a-fA-F0-9]{64})  axiom", checksum_text)
    actual_digest = hashlib.sha256(binary_payload).hexdigest()
    if checksum_match is None or not hmac.compare_digest(actual_digest, checksum_match.group(1).lower()):
        raise UpdateError("The AXIOM executable inside the macOS archive failed its SHA-256 verification.")
    return _replace_single_binary(
        destination,
        binary_payload,
        digest=digest,
        channel="macos_binary",
        tag=tag,
        release_channel=installation.get("release_channel"),
    )


def _extract_linux_bundle(payload: bytes, destination: Path) -> Path:
    """Extract a small set of regular files from a verified bundle without links."""
    destination.mkdir(parents=True, exist_ok=False)
    total_bytes = 0
    seen: set[str] = set()
    try:
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
            members = archive.getmembers()
            if len(members) > MAX_RELEASE_ARCHIVE_MEMBERS:
                raise UpdateError("The Linux release archive contains too many entries.")
            for member in members:
                name = member.name
                normalized_name = name[:-1] if name.endswith("/") and member.isdir() else name
                path_parts = normalized_name.split("/")
                path = Path(*path_parts)
                if (
                    not normalized_name
                    or normalized_name.startswith("/")
                    or "\\" in normalized_name
                    or any(part in {"", ".", ".."} for part in path_parts)
                    or not path.parts
                    or path.parts[0] != "AXIOM"
                    or normalized_name in seen
                ):
                    raise UpdateError("The Linux release archive contains an unsafe or duplicate path.")
                seen.add(normalized_name)
                if member.issym() or member.islnk() or not (member.isdir() or member.isfile()):
                    raise UpdateError("The Linux release archive contains a link or special file.")
                if member.size < 0:
                    raise UpdateError("The Linux release archive contains an invalid file size.")
                total_bytes += member.size
                if total_bytes > MAX_RELEASE_UNPACKED_BYTES:
                    raise UpdateError("The Linux release archive exceeds its unpacked size limit.")
                target = destination.joinpath(*path.parts)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise UpdateError("The Linux release archive contains an unreadable file.")
                with source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                os.chmod(target, 0o755 if member.mode & 0o111 else 0o644)
    except (tarfile.TarError, OSError, EOFError) as exc:
        if isinstance(exc, UpdateError):
            raise
        raise UpdateError(f"The verified Linux release archive could not be safely extracted: {exc}.") from None
    executable = destination / "AXIOM" / "AXIOM"
    try:
        executable_info = executable.lstat()
    except OSError:
        raise UpdateError("The Linux release archive is missing its AXIOM executable.") from None
    if not stat.S_ISREG(executable_info.st_mode) or not executable_info.st_mode & 0o111:
        raise UpdateError("The Linux release archive contains an invalid AXIOM executable.")
    return destination / "AXIOM"


def _install_linux_bundle(version: str, installation: dict[str, Any]) -> dict[str, Any]:
    tag = version if version.startswith("v") else f"v{version}"
    root_value = installation.get("install_root")
    if not isinstance(root_value, str) or not root_value:
        raise UpdateError("Could not locate the managed AXIOM Linux installation directory.")
    root = Path(root_value)
    if root.is_symlink() or not root.is_dir():
        raise UpdateError("The managed AXIOM installation directory is not a safe directory.")
    releases = root / "releases"
    if releases.is_symlink():
        raise UpdateError("The managed AXIOM releases directory must not be a symbolic link.")
    releases.mkdir(parents=True, exist_ok=True)
    new_release = releases / tag
    if new_release.exists() or new_release.is_symlink():
        raise UpdateError(f"AXIOM release directory already exists: {tag}. Remove it manually before retrying.")
    current = root / "current"
    previous_target: str | None = None
    if current.is_symlink():
        try:
            resolved_current = current.resolve(strict=True)
            if not resolved_current.is_dir() or resolved_current.parent != releases.resolve(strict=True):
                raise UpdateError("The managed AXIOM current symlink must target a version directory inside releases.")
            previous_target = os.readlink(current)
        except UpdateError:
            raise
        except (OSError, RuntimeError):
            raise UpdateError("The managed AXIOM current symlink does not resolve to a valid release directory.") from None
    elif current.exists():
        raise UpdateError("The managed AXIOM current path is not a symbolic link; refusing to replace it.")
    asset_name = f"AXIOM-{tag}-linux-x64.tar.gz"
    payload, digest = _release_asset_bytes(tag, asset_name, max_bytes=MAX_RELEASE_ASSET_BYTES)
    staging_root = Path(tempfile.mkdtemp(prefix=".axiom-update-", dir=root))
    activated = False
    try:
        extracted = _extract_linux_bundle(payload, staging_root / "extracted")
        os.replace(extracted, new_release)
        next_link = root / f".current-{uuid.uuid4().hex}"
        try:
            os.symlink(str(new_release), next_link, target_is_directory=True)
            os.replace(next_link, current)
            activated = True
        finally:
            next_link.unlink(missing_ok=True)
        _write_install_marker(
            root, channel="linux_onedir", tag=tag, source_ref=tag,
            release_channel=installation.get("release_channel"),
        )
    except (OSError, UpdateError) as exc:
        if activated:
            rollback_link = root / f".current-rollback-{uuid.uuid4().hex}"
            try:
                if previous_target is None:
                    current.unlink(missing_ok=True)
                else:
                    os.symlink(previous_target, rollback_link, target_is_directory=True)
                    os.replace(rollback_link, current)
            except OSError:
                # Preserve both releases rather than deleting the active path
                # when the previous current target cannot be restored.
                raise UpdateError(
                    "The new Linux release was staged but activation metadata failed, "
                    "and AXIOM could not restore the previous current symlink. Inspect the install directory before retrying."
                ) from None
            finally:
                rollback_link.unlink(missing_ok=True)
        if new_release.exists() and not (current.resolve(strict=False) == new_release):
            shutil.rmtree(new_release, ignore_errors=True)
        if isinstance(exc, UpdateError):
            raise
        raise UpdateError(f"Could not activate the verified Linux release: {exc}.") from None
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)
    return {
        "installed_version": tag.removeprefix("v"),
        "distribution": "linux_onedir",
        "verified_sha256": digest,
        "user_data_preserved": True,
        "restart_required": True,
        "activation": "atomic_symlink_swap",
    }

def _powershell_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _install_windows_executable(version: str, installation: dict[str, Any]) -> dict[str, Any]:
    tag = version if version.startswith("v") else f"v{version}"
    root_value = installation.get("install_root")
    if not isinstance(root_value, str) or not root_value:
        raise UpdateError("Could not locate the managed AXIOM Windows installation directory.")
    root = Path(root_value)
    if root.is_symlink() or not root.is_dir():
        raise UpdateError("The managed AXIOM Windows install directory is not safe.")
    destination = root / "AXIOM.exe"
    try:
        file_info = destination.lstat()
    except OSError:
        raise UpdateError("The managed AXIOM Windows executable was not found.") from None
    if not stat.S_ISREG(file_info.st_mode):
        raise UpdateError("The managed AXIOM Windows executable is not a regular file.")
    asset_name = f"AXIOM-{tag}-windows-x64.exe"
    payload, digest = _release_asset_bytes(tag, asset_name, max_bytes=MAX_RELEASE_ASSET_BYTES)
    stage = root / f"AXIOM.exe.new-{uuid.uuid4().hex}"
    backup = root / f"AXIOM.exe.previous-{uuid.uuid4().hex}"
    helper = root / f".axiom-update-{uuid.uuid4().hex}.ps1"
    stage.write_bytes(payload)
    os.chmod(stage, 0o600)
    marker = root / INSTALLER_MARKER
    marker_backup = root / f".{INSTALLER_MARKER}.previous-{uuid.uuid4().hex}"
    marker_stage = root / f".{INSTALLER_MARKER}.new-{uuid.uuid4().hex}"
    script = f"""$ErrorActionPreference = "Stop"
$destination = {_powershell_literal(str(destination))}
$staged = {_powershell_literal(str(stage))}
$backup = {_powershell_literal(str(backup))}
$marker = {_powershell_literal(str(marker))}
$markerBackup = {_powershell_literal(str(marker_backup))}
$markerStage = {_powershell_literal(str(marker_stage))}
$releaseTag = {_powershell_literal(tag)}
$releaseChannel = {_powershell_literal(str(installation.get("release_channel") or ("beta" if "-" in tag else "stable")))}
$markerBackedUp = $false
$markerPublished = $false
try {{
    while (Get-Process -Name "AXIOM" -ErrorAction SilentlyContinue) {{
        Start-Sleep -Milliseconds 350
    }}
    Move-Item -LiteralPath $destination -Destination $backup
    try {{
        Move-Item -LiteralPath $staged -Destination $destination
        & $destination --no-banner version | Out-Null
        if ($LASTEXITCODE -ne 0) {{ throw "AXIOM version check failed after update" }}
        $metadata = @{{ schema_version = 1; channel = "windows_exe"; release_tag = $releaseTag; source_ref = $releaseTag; release_channel = $releaseChannel }} | ConvertTo-Json -Compress
        [System.IO.File]::WriteAllText($markerStage, $metadata + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
        if (Test-Path -LiteralPath $marker) {{
            Move-Item -LiteralPath $marker -Destination $markerBackup
            $markerBackedUp = $true
        }}
        Move-Item -LiteralPath $markerStage -Destination $marker
        $markerPublished = $true
    }} catch {{
        if (Test-Path -LiteralPath $destination) {{ Remove-Item -LiteralPath $destination -Force -ErrorAction SilentlyContinue }}
        if (Test-Path -LiteralPath $backup) {{ Move-Item -LiteralPath $backup -Destination $destination }}
        if ($markerPublished -and (Test-Path -LiteralPath $marker)) {{ Remove-Item -LiteralPath $marker -Force -ErrorAction SilentlyContinue }}
        if ($markerBackedUp -and (Test-Path -LiteralPath $markerBackup)) {{ Move-Item -LiteralPath $markerBackup -Destination $marker }}
        throw
    }}
    # Cleanup is post-commit and deliberately non-fatal: a stale backup is
    # safer than rolling back a verified executable because cleanup failed.
    if (Test-Path -LiteralPath $backup) {{ Remove-Item -LiteralPath $backup -Force -ErrorAction SilentlyContinue }}
    if (Test-Path -LiteralPath $markerBackup) {{ Remove-Item -LiteralPath $markerBackup -Force -ErrorAction SilentlyContinue }}
}} finally {{
    foreach ($temporaryPath in @($staged, $markerStage)) {{
        if (Test-Path -LiteralPath $temporaryPath) {{ Remove-Item -LiteralPath $temporaryPath -Force -ErrorAction SilentlyContinue }}
    }}
}}
"""
    helper.write_text(script, encoding="utf-8")
    try:
        command = [
            "powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive",
            "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden",
            "-File", str(helper),
        ]
        creation_flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        subprocess.Popen(command, close_fds=True, creationflags=creation_flags)
    except OSError as exc:
        stage.unlink(missing_ok=True)
        helper.unlink(missing_ok=True)
        raise UpdateError(f"Could not schedule the verified Windows update: {exc}.") from None
    return {
        "installed_version": tag.removeprefix("v"),
        "distribution": "windows_exe",
        "verified_sha256": digest,
        "user_data_preserved": True,
        "restart_required": True,
        "activation": "scheduled_after_process_exit",
    }


def _install_source_venv(version: str, installation: dict[str, Any]) -> dict[str, Any]:
    tag = version if version.startswith("v") else f"v{version}"
    root_value = installation.get("install_root")
    if not isinstance(root_value, str) or not root_value:
        raise UpdateError("Could not locate the source-based AXIOM virtual environment.")
    root = Path(root_value)
    python_path = Path(sys.executable).resolve(strict=False)
    if root.is_symlink() or not root.is_dir() or not python_path.is_file():
        raise UpdateError("The source-based AXIOM installation could not be verified.")
    command = [
        sys.executable, "-m", "pip", "install", "--upgrade", "--no-input",
        "--disable-pip-version-check",
        f"git+https://github.com/manit6752025/AXIOM-AI.git@{tag}",
    ]
    try:
        completed = subprocess.run(command, check=False, timeout=900)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise UpdateError(f"Could not run the source-based AXIOM update: {exc}.") from None
    if completed.returncode != 0:
        raise UpdateError(
            f"Could not install AXIOM {tag} from its release source (exit code {completed.returncode}). "
            "Your workspaces and model files were not touched."
        )
    _write_install_marker(
        root, channel="python_venv_source", tag=tag, source_ref=tag,
        release_channel=installation.get("release_channel"),
    )
    return {
        "installed_version": tag.removeprefix("v"),
        "distribution": "python_venv_source",
        "user_data_preserved": True,
        "restart_required": True,
    }


def download_and_install_for_installation(
    version: str,
    installation: dict[str, Any] | None = None,
    *,
    release_channel: str | None = None,
) -> dict[str, Any]:
    """Update using the detected install method rather than assuming a PyPI install."""
    _version_key(version)
    detected = dict(installation if installation is not None else detect_installation())
    if release_channel is not None:
        if release_channel not in {"beta", "stable"}:
            raise UpdateError("Release channel must be 'beta' or 'stable'.")
        detected["release_channel"] = release_channel
    channel = detected.get("channel")
    if channel == "linux_onedir":
        return _install_linux_bundle(version, detected)
    if channel == "linux_singlefile":
        return _install_linux_singlefile(version, detected)
    if channel == "linux_appimage":
        return _install_appimage(version, detected)
    if channel == "macos_binary":
        return _install_macos_binary(version, detected)
    if channel == "windows_exe":
        return _install_windows_executable(version, detected)
    if channel == "python_venv_source":
        return _install_source_venv(version, detected)
    if channel == "python_environment":
        return download_and_install(version)
    if channel == "source_checkout":
        raise UpdateError(
            "AXIOM is running from a source checkout. Update that checkout with Git so local modifications are preserved."
        )
    if channel == "linux_deb":
        raise UpdateError(
            "This installation is managed by dpkg/apt. Use the package manager or install the matching verified .deb instead of replacing package-owned files."
        )
    if channel == "windows_msi":
        raise UpdateError(
            "This installation is managed by Windows Installer. Update or reinstall the matching AXIOM MSI instead of replacing MSI-owned files."
        )
    raise UpdateError("This AXIOM installation method is not supported by the automatic updater.")




__all__ = [
    "UpdateError", "compare_versions", "pypi_version_for_release", "fetch_latest_release",
    "check_for_update", "download_and_install", "detect_installation", "public_installation_info",
    "get_update_status", "download_and_install_for_installation",
]
