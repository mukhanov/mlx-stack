"""The MFLUX runtime: a second Python environment the app installs on
demand with its bundled uv, pinned by Backend/runtimes/mflux/uv.lock.

Users who only serve text models never pay for it: nothing is installed
until the first image model is selected. The lock pins mflux and every
transitive package (torch, opencv, transformers, mlx …), so an app release
installs the same runtime on every machine; upgrading the runtime is an
explicit code change (a new lock), never a silent `pip install -U`.

state.json under ~/.mlx-stack/runtimes/mflux/ carries the lifecycle for the
window: not_installed → installing (stage, progress) → installed | error.
Repair deletes the environment and installs again; remove deletes it.
"""
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

from . import ui
from .applog import log
from .config import write_json

PINNED_VERSION = "0.24.0"
PYTHON = "3.12"
STATES = ("not_installed", "installing", "installed", "error")

_DOWNLOADING = re.compile(r"^Downloading (\S+) \(([\d.]+)([KMG])i?B\)")
_DOWNLOADED = re.compile(r"^\s*Downloaded (\S+)")
_RESOLVED = re.compile(r"^Resolved (\d+) packages")
_PREPARED = re.compile(r"^Prepared (\d+) packages")
_INSTALLED = re.compile(r"^(?:Installed|Audited) (\d+) packages")


def backend_dir() -> Path:
    """The backend directory the app shipped (…/Resources/backend), where
    the runtime lockfile lives next to the package. The launcher exports it;
    without the variable (a checkout, or the package imported on its own)
    it is the parent of this package."""
    return Path(os.environ.get("MLX_STACK_BACKEND_DIR")
                or Path(__file__).resolve().parent.parent)


def source_dir() -> Path:
    """Backend/runtimes/mflux — inside the app bundle, or this checkout."""
    return backend_dir() / "runtimes" / "mflux"


def bundled_uv() -> str | None:
    """The uv that ships inside MLX Stack.app (Resources/bin/uv), else one on
    PATH — a development checkout has no bundle."""
    bundled = backend_dir().parent / "bin" / "uv"
    if bundled.is_file() and os.access(bundled, os.X_OK):
        return str(bundled)
    return shutil.which("uv")


def hardware_check() -> list[str]:
    """Why MFLUX cannot run on this machine; empty when it can."""
    problems = []
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        problems.append("MFLUX needs Apple Silicon; this is "
                        f"{platform.system()} {platform.machine()}")
    ver = platform.mac_ver()[0]
    try:
        if tuple(int(x) for x in ver.split(".")[:2]) < (14, 0):
            problems.append(f"macOS 14 or later is required; this is {ver}")
    except ValueError:
        pass
    if not bundled_uv():
        problems.append("uv is missing; reinstall MLX Stack.app")
    if not (source_dir() / "uv.lock").is_file():
        problems.append(f"the runtime lockfile is missing at {source_dir()}")
    return problems


def _stamp() -> str:
    digest = hashlib.sha256()
    for name in ("pyproject.toml", "uv.lock"):
        digest.update((source_dir() / name).read_bytes())
    return digest.hexdigest()[:32]


class MfluxRuntime:
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = cfg.home / "runtimes" / "mflux"
        self.venv = self.root / "venv"
        self.state_path = self.root / "state.json"
        self.log_path = cfg.home / "logs" / "mflux-install.log"
        self.lock = threading.Lock()
        self.thread = None
        self.state = self._load()
        if self.state["status"] == "installing":
            # a run that died mid-install: the environment is not to be trusted
            self.state = {**self.state, "status": "error",
                          "error": "the installation was interrupted; repair it"}
            self._save()

    # --- state -------------------------------------------------------------------

    def _load(self) -> dict:
        try:
            state = json.loads(self.state_path.read_text())
            if isinstance(state, dict) and state.get("status") in STATES:
                return state
        except (OSError, ValueError, AttributeError):
            pass
        return {"status": "not_installed", "version": None, "stamp": None}

    def _save(self) -> None:
        try:
            write_json(self.state_path, self.state)
        except OSError:
            pass

    @property
    def python(self) -> str:
        return str(self.venv / "bin" / "python")

    def ready(self) -> bool:
        """The environment exists and holds the pinned MFLUX."""
        if self.state.get("status") != "installed":
            return False
        if not os.access(self.python, os.X_OK):
            return False
        if self.state.get("stamp") != _stamp():
            return False   # the app brought a new lock: upgrade needed
        return self.state.get("version") == PINNED_VERSION

    def installed_version(self) -> str | None:
        try:
            out = subprocess.run(
                [self.python, "-c",
                 "import importlib.metadata as m; print(m.version('mflux'))"],
                capture_output=True, text=True, timeout=60)
            return out.stdout.strip() if out.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    def status(self) -> dict:
        with self.lock:
            state = dict(self.state)
        state.update(ready=self.ready(), pinned=PINNED_VERSION,
                     python=self.python if state["status"] == "installed" else None,
                     path=str(self.venv),
                     download_bytes=int(state.get("download_bytes") or 0),
                     download_total=int(state.get("download_total") or 0))
        return state

    # --- lifecycle ---------------------------------------------------------------

    def ensure(self) -> bool:
        """True when the runtime can be used now. Otherwise an installation
        or upgrade starts in the background (once) and this returns False."""
        if self.ready():
            return True
        with self.lock:
            if self.thread is None or not self.thread.is_alive():
                self.install()
        return False

    def install(self) -> bool:
        """Install or upgrade in the background. Callers hold the lock."""
        problems = hardware_check()
        if problems:
            self.state = {**self.state, "status": "error", "error": "; ".join(problems)}
            self._save()
            return False
        self.state = {"status": "installing", "version": None, "stamp": None,
                      "stage": "preparing", "started": time.time(), "error": None,
                      "download_bytes": 0, "download_total": 0, "packages": 0,
                      "log_tail": []}
        self._save()
        self.thread = threading.Thread(target=self._install, name="mflux-install",
                                       daemon=True)
        self.thread.start()
        return True

    def repair(self) -> bool:
        """Delete the environment and install again."""
        with self.lock:
            self._delete_venv()
            return self.install()

    def remove(self) -> None:
        with self.lock:
            self._delete_venv()
            self.state = {"status": "not_installed", "version": None, "stamp": None}
            self._save()
            try:
                self.state_path.unlink(missing_ok=True)
            except OSError:
                pass

    def _delete_venv(self) -> None:
        shutil.rmtree(self.venv, ignore_errors=True)

    def _install(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(self.venv)}
        env.pop("VIRTUAL_ENV", None)
        cmd = [bundled_uv(), "sync", "--project", str(source_dir()),
               "--locked", "--no-dev", "--python", PYTHON]
        log.info("mflux runtime: installing (%s)", " ".join(cmd))
        prog = {"sizes": {}, "done": set()}     # package -> bytes; packages done
        tail: list[str] = []
        try:
            with open(self.log_path, "ab") as logf:
                logf.write(f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%S')} {' '.join(cmd)}\n".encode())
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, env=env)
                assert proc.stdout is not None
                for raw in proc.stdout:
                    line = raw.decode("utf-8", "replace").rstrip()
                    logf.write((line + "\n").encode())
                    logf.flush()
                    tail = [*tail[-29:], line]
                    self._progress(line, prog, tail)
                status = proc.wait()
        except OSError as exc:
            self._fail(f"could not start uv: {exc}")
            return
        if status != 0:
            self._fail(f"uv sync exited with status {status}", tail)
            return
        version = self.installed_version()
        if version != PINNED_VERSION:
            self._fail(f"the environment reports mflux {version or 'missing'},"
                       f" expected {PINNED_VERSION}", tail)
            return
        with self.lock:
            self.state = {**self.state, "status": "installed", "version": version,
                          "stamp": _stamp(), "stage": "done", "error": None,
                          "finished": time.time(), "log_tail": tail[-20:]}
            self._save()
        log.info("mflux runtime: installed mflux %s", version)

    def _progress(self, line: str, prog: dict, tail: list) -> None:
        """Turn one uv output line into state: the stage, and while packages
        download, the bytes done of the bytes announced."""
        update = {"log_tail": tail[-20:]}
        if m := _RESOLVED.match(line):
            update.update(stage="downloading", packages=int(m[1]))
        elif m := _DOWNLOADING.match(line):
            scale = {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3}[m[3]]
            prog["sizes"][m[1]] = int(float(m[2]) * scale)
            update.update(stage="downloading",
                          download_total=sum(prog["sizes"].values()))
        elif m := _DOWNLOADED.match(line):
            prog["done"].add(m[1])
            update["download_bytes"] = sum(prog["sizes"].get(n, 0)
                                           for n in prog["done"])
        elif _PREPARED.match(line):
            update.update(stage="installing",
                          download_bytes=update.get("download_total")
                          or self.state.get("download_total"))
        elif _INSTALLED.match(line):
            update["stage"] = "verifying"
        with self.lock:
            self.state = {**self.state, **update}
            self._save()

    def _fail(self, reason: str, tail=()) -> None:
        with self.lock:
            self.state = {**self.state, "status": "error", "error": reason,
                          "stage": "failed", "finished": time.time(),
                          "log_tail": list(tail)[-20:]}
            self._save()
        log.error("mflux runtime: %s", reason)

    def summary(self) -> dict:
        """For the monitor snapshot."""
        state = self.status()
        return {"status": state["status"], "ready": state["ready"],
                "version": state.get("version"), "pinned": PINNED_VERSION,
                "stage": state.get("stage"), "error": state.get("error"),
                "download_bytes": state["download_bytes"],
                "download_total": state["download_total"],
                "log_tail": (state.get("log_tail") or [])[-5:]}


def human_progress(state: dict) -> str:
    """One line for the window: what the installation is doing."""
    if state["status"] == "installed":
        return f"mflux {state.get('version')} installed"
    if state["status"] == "error":
        return state.get("error") or "installation failed"
    if state["status"] != "installing":
        return "not installed"
    total = state.get("download_total") or 0
    done = state.get("download_bytes") or 0
    if state.get("stage") == "downloading" and total:
        return (f"downloading dependencies · {done * 100 / total:.0f}% · "
                f"{ui.human_bytes(done)}/{ui.human_bytes(total)}")
    return {"preparing": "preparing the environment",
            "downloading": "downloading dependencies",
            "installing": "installing packages",
            "verifying": "verifying the runtime"}.get(state.get("stage"), "installing")
