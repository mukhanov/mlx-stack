"""Phollama backend: a managed binary that serves GGUF models as an
alternative to llama-server. The engine is a launch setting of the model
(OLLMLX_GGUF_ENGINE, config.GGUF_ENGINES).

Each MLX Stack release pins a reviewed Phollama release and its SHA-256. The
archive is verified before extraction and kept by version under
~/.mlx-stack/phollama. Upgrades are explicit code changes, not silent ones:
the project is young and its flags move between releases.

Three facts shape how the stack runs it (verified on v0.13.0): the server
listens only once the model is loaded, it refuses every request without the
key given as --api-key, and it names the model after the GGUF's own
general.name instead of a flag. So the proxy, the watchdog and the Monitor
send the stack's local key, and the proxy learns that name from /v1/models
once the server is up (servers.start_phollama)."""
import json
import platform
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

from . import ui
from .config import stack_home
from .llamacpp import _download_verified
from .net import HOST

VERSION = "v0.13.0"
_SHA256 = "0a7a7ab1f0f6cef007c1bee2c37b133d8ce40aff0430db1e7f696ab5ccb923a1"
_DOWNLOAD = ("https://github.com/yuuichieguchi/Phollama/releases/download/"
             f"{VERSION}/Phollama-{VERSION}-darwin-arm64.tar.gz")
# The darwin-arm64 release is built without a deployment target, so it carries
# the build host's minimum (vtool -show-build: minos 27.0)
_MIN_MACOS = (27, 0)


def _root() -> Path:
    return stack_home() / "phollama"


def _macos_version() -> tuple[int, int]:
    major, _sep, rest = platform.mac_ver()[0].partition(".")
    return int(major or 0), int(rest.partition(".")[0] or 0)


def unavailable(override: str = "") -> str | None:
    """Why Phollama cannot be used on this Mac, or None when it can. A binary
    named by OLLMLX_PHOLLAMA is trusted whatever the macOS version — the way
    to run a self-built Phollama below the managed release's minimum."""
    if override or _macos_version() >= _MIN_MACOS:
        return None
    return (f"Phollama {VERSION} needs macOS {_MIN_MACOS[0]} or later; this Mac"
            f" runs {platform.mac_ver()[0] or 'an unknown macOS'}. A self-built"
            " binary works through OLLMLX_PHOLLAMA.")


def moe_cache_mib() -> int:
    """The expert cache a disk model gets: an eighth of the RAM, 2 to 16
    GiB. --cpu-moe alone leaves it at 4 GiB; Phollama's own auto-tune goes
    up to 10 GiB on 40 GiB of RAM."""
    return min(16, max(2, ui.total_ram_gb() // 8)) * 1024


def moe_cache_bytes() -> int:
    return moe_cache_mib() * 1024 ** 2


def _download() -> str:
    root = _root()
    ui.info(f"Downloading Phollama {VERSION} (~5MB) from GitHub releases")
    root.mkdir(parents=True, exist_ok=True)
    tar_path = root / f"Phollama-{VERSION}.tar.gz"
    _download_verified(_DOWNLOAD, tar_path, _SHA256, f"Phollama {VERSION}")
    dest = root / VERSION
    try:
        with tarfile.open(tar_path) as tf:
            # filter="data" (py3.12+): refuses path traversal / absolute
            # members; the macOS AppleDouble side files (._*) are skipped
            members = [m for m in tf.getmembers()
                       if not PurePosixPath(m.name).name.startswith("._")]
            tf.extractall(dest, members=members, filter="data")
    finally:
        tar_path.unlink(missing_ok=True)
    binary = dest / "Phollama"
    if not binary.is_file():
        raise SystemExit(f"   Phollama missing in the extracted {VERSION} tarball")
    binary.chmod(0o755)
    ui.ok(f"Phollama {VERSION} installed at {binary}")
    return str(binary)


def ensure_binary(override: str) -> str:
    """Absolute path to the Phollama binary: the file OLLMLX_PHOLLAMA names,
    else the managed release-pinned download under ~/.mlx-stack/phollama.
    Unlike llama-server, a Phollama on PATH is not picked up: only the pinned
    release is known to take the flags servers.start_phollama passes."""
    if override:
        p = Path(override).expanduser()
        if p.is_file():
            return str(p)
        raise SystemExit(f"   OLLMLX_PHOLLAMA={override} — not a file")
    binary = _root() / VERSION / "Phollama"
    if binary.is_file():
        return str(binary)
    return _download()


def _get(port: int, key: str, path: str, timeout: float = 5) -> dict | None:
    """A JSON object from the server on `port`, or None when it is not up
    (it listens only once its model is loaded) or answers something else."""
    req = urllib.request.Request(f"http://{HOST}:{port}{path}",
                                 headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def served_model(port: int, key: str) -> str:
    """The name the server on `port` answers to — its first listed model.
    Empty when it lists none."""
    data = (_get(port, key, "/v1/models") or {}).get("data")
    first = data[0] if isinstance(data, list) and data else None
    if isinstance(first, dict) and isinstance(first.get("id"), str):
        return first["id"]
    return ""


def telemetry(port: int, key: str) -> dict | None:
    """GET /v1/telemetry: the slots, the requests that finished, memory.
    Polled once per snapshot, so it must not wait long for a hung server."""
    return _get(port, key, "/v1/telemetry", timeout=2)
