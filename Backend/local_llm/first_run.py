"""First run. On a Mac where MLX Stack has never downloaded a model, the app
fetches the checkpoint recommended for this much memory, loads it and
updates the coding agents' configurations by itself, so a fresh install is
usable without a trip through the catalog. Whatever it decides is written to
~/.mlx-stack/setup.json once and never decided again; install.sh may write
that record first, to name the model or to opt out."""
import json
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from . import applog, hf, models, monitor, ui
from .config import write_json

RECORD = "setup.json"
# working space the Mac keeps beside the weights: a download holds partial
# files, and the system needs room of its own
DISK_MARGIN = 8 * 1024 ** 3
# outcomes that end the first run for good, whatever later launches see
FINAL = ("started", "downloaded", "cancelled", "failed", "skipped")


def free_bytes(path) -> int:
    """Free space on the volume that will hold the download."""
    path = Path(path)
    while not path.exists() and path.parent != path:
        path = path.parent
    return shutil.disk_usage(path).free


class FirstRun:
    """Runs once per install, on a thread of the API process. `state()` is
    what the app shows; None when there is nothing to show."""

    def __init__(self, cfg, controller):
        self.cfg = cfg
        self.controller = controller
        self.path = cfg.home / RECORD
        self.lock = threading.Lock()
        self._phase = None      # choosing, downloading, loading, or an end state
        self.model = None
        self.reason = None

    def state(self):
        with self.lock:
            if self._phase is None:
                return None
            downloads = self.controller.downloads
            job = (downloads.progress(self.model)
                   if downloads and self._phase == "downloading" else {})
            return {"phase": self._phase, "model": self.model,
                    "reason": self.reason,
                    "bytes": job.get("bytes", 0), "total": job.get("total", 0),
                    "rate": job.get("rate", 0.0), "paused": job.get("paused", False)}

    def run(self):
        try:
            self._run()
        except Exception as exc:  # noqa: BLE001 — the API must outlive its first run
            applog.log.exception("first run failed: %s", exc)
            self._end("failed", f"{type(exc).__name__}: {exc}")

    # --- the run -----------------------------------------------------------

    def _run(self):
        record = self._record()
        outcome = record.get("outcome")
        if outcome in FINAL:
            return                 # decided on an earlier launch, or by install.sh
        controller = self.controller
        downloads = controller.downloads
        if outcome == "requested":
            model = str(record.get("model") or "").strip()
            if not model:
                self._end(None, "install.sh named no model", "skipped")
                return
        elif controller.models:
            self._end(None, "models are already installed", "skipped")
            return
        elif monitor.port_ok(self.cfg.mlx_port):
            self._end(None, "a stack started outside MLX Stack is using the"
                       " model port", "skipped")
            return
        else:
            # a download still running from the launch before is this run's
            # own: its record is written only once it ends
            active = sorted(downloads.active_ids()) if downloads else []
            self._show("choosing")
            model = active[0] if len(active) == 1 else self._choose()
            if model is None:
                return             # _choose wrote why
        self.model = model
        self._show("downloading", model)
        if downloads is None:
            self._end("failed", "downloads are not available")
            return
        status, body = downloads.start(model)
        if status == 200:
            self._load()
            return
        if status != 202:
            self._end("failed", f"the download did not start: "
                       f"{body.get('error', status)}")
            return
        while downloads.active(model):
            time.sleep(1)
        controller.refresh_models()
        error = downloads.error(model)
        if error:
            self._end("failed", f"the download did not finish: {error}")
        elif model not in controller.models:
            self._end("cancelled")
        else:
            self._load()

    def _choose(self):
        """The first checkpoint recommended for this much memory that also
        fits the free disk, or None — with the failure recorded."""
        free = free_bytes(self.cfg.hf_hub)
        short = []
        for model in models.models_for_ram(ui.total_ram_gb()):
            size = hf.repo_size(model, self.cfg.hf_token)
            if not size:
                self._end("failed", f"Hugging Face did not answer, so the size"
                           f" of {model} is unknown")
                return None
            if size + DISK_MARGIN <= free:
                return model
            short.append(f"{model} ({ui.human_bytes(size)})")
        self._end("failed", "not enough free disk for a model that fits this"
                   f" Mac: {', '.join(short)} needed, {ui.human_bytes(free)} free")
        return None

    def _load(self):
        """The weights are on disk. The app loads the model as it would from
        Load…, updating the coding agents' configurations: the point of the
        first run."""
        status, body = self.controller.start(self.model, config_write_consent=True)
        if status != 202:
            # the model stays under Downloaded; Load… takes it from here
            self._end("downloaded", str(body.get("error", status)))
            return
        self._end("loading", outcome="started")
        # the banner stays while the model runs; a launch that fails is the
        # Monitor's news, not this one's
        while self.controller.running:
            time.sleep(1)
        with self.lock:
            self._phase = None

    # --- bookkeeping -------------------------------------------------------

    def _record(self) -> dict:
        try:
            blob = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}
        return blob if isinstance(blob, dict) else {}

    def _show(self, phase, model=None, reason=None):
        with self.lock:
            self._phase, self.model, self.reason = phase, model, reason

    def _end(self, phase, reason=None, outcome=None):
        """Show the end state and make it permanent: no later launch
        decides again."""
        self._show(phase, self.model, reason)
        write_json(self.path, {
            "version": 1, "outcome": outcome or phase, "model": self.model,
            "reason": reason,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        applog.log.info("first run: %s — %s", outcome or phase,
                        reason or self.model)
