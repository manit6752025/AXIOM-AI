# Installing AXIOM

Choose the installation method that fits your machine. The installer downloads published release assets; it does not build models, install model weights, or configure provider credentials.

## Quick install

### Windows (PowerShell)

Open PowerShell as your normal user; administrator rights are not required. Run:

```powershell
irm https://raw.githubusercontent.com/manit6752025/AXIOM-AI/main/installers/install.ps1 | iex
```

The script defaults to the beta channel, or accepts `-Channel stable` to select the latest non-prerelease release. It downloads the Windows x64 executable and checksum manifest, verifies SHA-256 before installing, stages the replacement, runs a version check, and restores the previous executable if verification fails. It asks before replacing an existing installation.

To inspect the script first or pin a release, download it and run it locally:

```powershell
Invoke-WebRequest https://raw.githubusercontent.com/manit6752025/AXIOM-AI/main/installers/install.ps1 -OutFile .\install-axiom.ps1
Get-Help .\install-axiom.ps1 -Full
.\install-axiom.ps1 -Tag v0.3.0-beta.6
```

Options include `-Tag` to pin a published release (the channel is inferred from the tag when `-Channel` is omitted), `-Channel beta|stable` to select the release stream, `-InstallDir` to choose the install directory, `-Force` to skip the overwrite prompt, and `-NoPathUpdate` to leave PATH unchanged. The installer refuses a missing or mismatched checksum and records the install method for future `axiom update` operations.

### Linux x86_64, macOS, and other Linux architectures

```bash
curl -fsSL https://raw.githubusercontent.com/manit6752025/AXIOM-AI/main/installers/install.sh | bash
```

The Bash installer defaults to beta. Set `AXIOM_RELEASE_CHANNEL=stable` before piping the script to `bash` to select the latest stable release, or set `AXIOM_RELEASE_TAG` to pin an exact published tag. On Linux x86_64, the script downloads the onedir release bundle and verifies it against `SHA256SUMS` before activation. On macOS and non-x86 Linux, it creates a Python virtual environment and installs from the selected release tag; Python 3.11+ and Git are required for these source installs. A custom `AXIOM_SOURCE_REF` is recorded as a manual source checkout and is not automatically switched to another ref later.

## Useful Bash options

Set environment variables before running the script to customise the installation:

| Variable | Purpose |
| --- | --- |
| `AXIOM_RELEASE_TAG` | Pin a published release, e.g. `v0.3.0-beta.8` |
| `AXIOM_RELEASE_CHANNEL` | `beta` (default) or `stable`; controls the release selected when no tag is pinned |
| `AXIOM_SOURCE_REF` | Custom Git ref for source-based installs; custom refs require manual Git updates |
| `AXIOM_INSTALL_DIR` | Absolute path for release files and the virtual environment |
| `AXIOM_BIN_DIR` | Absolute path for the `axiom` launcher |

Use `--help` to see shell installer usage. Both installers verify downloaded release payloads before use.

## Verify and try it

Open a new terminal after installation and run:

```bash
axiom version
axiom update --check
axiom update
axiom --help
axiom doctor
axiom init my-ai
cd my-ai
axiom project validate
axiom config validate
```

On PowerShell, the same commands work after reopening the terminal. If `axiom` is not found, check that `~/.local/bin` (Linux/macOS) or `%LOCALAPPDATA%\AXIOM` (Windows) is on PATH.

## Keeping AXIOM current

The Control Center includes a **Software updates** page which detects whether
AXIOM was installed as a Linux bundle, Windows executable, managed source
virtual environment, or ordinary Python package. It checks the channel saved
by the installer and only changes the application after you confirm.

The terminal equivalent is `axiom update --check` followed by `axiom update`;
use `axiom update --auto` for an explicitly requested non-interactive update.
Pass `--channel stable` or `--channel beta` to override the recorded channel.
Source checkouts and custom source refs remain manual Git updates so local
changes are not overwritten. See [Software updates](../docs/Updates.md) for
asset verification, rollback, and data-preservation details.

## Troubleshooting

- **No published release found:** open [GitHub Releases](https://github.com/manit6752025/AXIOM-AI/releases). A tag in the source tree is not necessarily a published release with downloadable assets.
- **Checksum missing or incorrect:** stop; do not bypass verification. Check the release assets and retry later.
- **Python or Git missing:** source installs on macOS/non-x86 Linux require Python 3.11+ and Git.
- **Command not found:** reopen the terminal after PATH changes, or add the printed bin directory to PATH.
- **Permission errors:** prefer a user-owned install directory; do not run the installer as root unless you intentionally configured user paths and understand the consequences.

## Privacy and network behavior

The installer contacts GitHub to identify a release and download assets. It does not include API keys or model weights. Local project checks run on your machine; commands that query model hubs or providers may use the network. Review a generated support bundle before sharing it.

See the [project README](../README.md), [CLI guide](../docs/CLI-GUIDE.md), and [changelog](../docs/CHANGELOG.md) for next steps and release details.
