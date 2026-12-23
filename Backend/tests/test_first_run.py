"""The first run of a fresh install: one decision, written down, never again."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from local_llm import first_run, models

GB = 1024 ** 3
BIG = "mlx-community/Qwen3-235B-A22B-3bit"
MID = "mlx-community/Qwen3-30B-A3B-4bit"
SMALL = "mlx-community/Qwen3-8B-4bit"


class FakeDownloads:
    """What the first run needs of the download manager: start, then the
    job's life. `ending` is what becomes of the job: complete, error,
    cancelled (gone without arriving) or refuse (never started)."""

    def __init__(self, ending="complete", complete=False):
        self.ending = ending
        self.complete = complete
        self.started = []
        self.errors = {}
        self.live = set()
        self.polls = 0

    def start(self, model):
        self.started.append(model)
        if self.ending == "refuse":
            return 500, {"error": "the worker could not start"}
        if self.complete:
            return 200, {"downloaded": model}
        self.live.add(model)
        return 202, {"downloading": model}

    def active_ids(self):
        return set(self.live)

    def active(self, model):
        self.polls += 1
        if self.polls > 2:
            if self.ending == "error":
                self.errors[model] = "download exited with status 1"
            self.live.clear()
        return model in self.live

    def error(self, model):
        return self.errors.get(model)

    def progress(self, model):
        if model not in self.live:
            return {}
        return {"bytes": 5 * GB, "total": 10 * GB, "rate": 1e6, "paused": True}


class FakeController:
    def __init__(self, downloaded=()):
        self.models = list(downloaded)
        self.downloads = None
        self.starts = []
        self.answer = (202, {"model": "?"})
        self.alive_reads = 0

    def refresh_models(self, downloaded=None):
        if downloaded is None and self.downloads.ending == "complete":
            self.models = sorted(set(self.models) | set(self.downloads.started))

    def start(self, model, config_write_consent=False):
        self.starts.append((model, config_write_consent))
        return self.answer

    @property
    def running(self):
        self.alive_reads += 1
        return self.alive_reads <= 3


class FirstRunTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="mlx-stack-first-run-"))
        self.addCleanup(shutil.rmtree, self.home, True)
        self.cfg = SimpleNamespace(home=self.home, hf_hub=self.home / "hub",
                                   hf_token=None, mlx_port=29797)
        self.controller = FakeController()
        self.downloads = FakeDownloads()
        self.controller.downloads = self.downloads
        self.patches = [
            patch.object(first_run.monitor, "port_ok", return_value=False),
            patch.object(first_run.ui, "total_ram_gb", return_value=24),
            patch.object(first_run, "free_bytes", return_value=500 * GB),
            patch.object(first_run.hf, "repo_size",
                         side_effect=lambda repo, _t, *a, **k: 19 * GB),
            patch.object(first_run.time, "sleep", lambda _s: None),
        ]
        for pinned in self.patches:
            pinned.start()
            self.addCleanup(pinned.stop)
        self.first = first_run.FirstRun(self.cfg, self.controller)

    def record(self):
        return json.loads((self.home / first_run.RECORD).read_text())

    def test_a_fresh_install_downloads_and_loads_the_recommended_model(self):
        self.first.run()
        self.assertEqual(self.downloads.started, [MID])
        # the coding agents' configurations are the point: the load consents
        self.assertEqual(self.controller.starts, [(MID, True)])
        self.assertEqual(self.record()["outcome"], "started")
        self.assertEqual(self.controller.models, [MID])
        self.assertIsNone(self.first.state())      # the model runs; the banner goes

    def test_the_recommendation_fits_every_memory_tier(self):
        # the catalog hides what does not fit, so a larger "recommended"
        # would be a mark nobody could see
        expected = {16: SMALL, 24: MID, 32: MID, 64: MID, 96: MID, 128: BIG}
        for ram, model in expected.items():
            self.assertEqual(models.recommend_for_ram(ram), model, ram)
        for ram in (8, 16, 20, 24, 32, 36, 48, 64, 80, 96, 128, 192):
            estimate = models.ram_estimate_gb(models.recommend_for_ram(ram))
            self.assertLessEqual(estimate, ram, ram)

    def test_an_install_that_already_has_models_is_left_alone(self):
        self.controller.models = ["org/earlier"]
        self.first.run()
        self.assertEqual(self.downloads.started, [])
        self.assertEqual(self.controller.starts, [])
        self.assertEqual(self.record()["outcome"], "skipped")
        self.assertIsNone(self.first.state())

    def test_a_stack_from_a_terminal_postpones_the_first_run(self):
        first_run.monitor.port_ok.return_value = True
        self.first.run()
        self.assertEqual(self.downloads.started, [])
        self.assertEqual(self.record()["outcome"], "skipped")
        self.assertIn("model port", self.record()["reason"])

    def test_a_decided_record_is_never_revisited(self):
        for outcome in ("failed", "cancelled", "skipped", "started",
                        "downloaded"):
            self.first.path.write_text(json.dumps({"outcome": outcome}))
            self.first.run()
        self.assertEqual(self.downloads.started, [])
        self.assertIsNone(self.first.state())

    def test_install_sh_can_name_the_model(self):
        self.first.path.write_text(json.dumps(
            {"outcome": "requested", "model": "org/chosen"}))
        self.controller.models = ["org/earlier"]      # named beats everything
        self.first.run()
        self.assertEqual(self.downloads.started, ["org/chosen"])
        self.assertEqual(self.controller.starts, [("org/chosen", True)])

    def test_install_sh_can_opt_out(self):
        self.first.path.write_text(json.dumps(
            {"outcome": "skipped", "reason": "install.sh --no-setup"}))
        self.first.run()
        self.assertEqual(self.downloads.started, [])
        self.assertEqual(json.loads(self.first.path.read_text())["reason"],
                         "install.sh --no-setup")

    def test_a_failed_download_is_recorded_and_not_retried(self):
        self.downloads.ending = "error"
        self.first.run()
        self.assertEqual(self.first.state()["phase"], "failed")
        self.assertIn("status 1", self.first.state()["reason"])
        self.assertEqual(self.record()["outcome"], "failed")
        again = first_run.FirstRun(self.cfg, self.controller)
        again.run()
        self.assertEqual(self.downloads.started, [MID])

    def test_a_cancelled_download_ends_the_first_run(self):
        self.downloads.ending = "cancelled"
        self.first.run()
        self.assertEqual(self.first.state()["phase"], "cancelled")
        self.assertEqual(self.record()["outcome"], "cancelled")
        self.assertEqual(self.controller.starts, [])

    def test_a_download_that_cannot_start_is_a_failure(self):
        self.downloads.ending = "refuse"
        self.first.run()
        self.assertEqual(self.record()["outcome"], "failed")
        self.assertIn("the worker could not start", self.record()["reason"])

    def test_a_model_already_on_disk_is_loaded_without_a_download(self):
        self.downloads.complete = True
        self.first.run()
        self.assertEqual(self.controller.starts, [(MID, True)])
        self.assertEqual(self.record()["outcome"], "started")

    def test_a_download_from_the_launch_before_is_finished(self):
        # the app was quit mid-download: the manager resumed that one job,
        # and the record does not exist yet
        self.downloads.live = {MID}
        self.first.run()
        self.assertEqual(self.downloads.started, [MID])
        self.assertEqual(self.controller.starts, [(MID, True)])

    def test_the_next_smaller_model_when_the_disk_is_short(self):
        first_run.ui.total_ram_gb.return_value = 128
        first_run.free_bytes.return_value = 60 * GB
        first_run.hf.repo_size.side_effect = (
            lambda repo, _t, *a, **k: 107 * GB if repo == BIG else 19 * GB)
        self.first.run()
        self.assertEqual(self.downloads.started, [MID])

    def test_nothing_is_downloaded_when_no_model_fits_the_disk(self):
        first_run.free_bytes.return_value = 10 * GB
        self.first.run()
        self.assertEqual(self.downloads.started, [])
        self.assertEqual(self.record()["outcome"], "failed")
        self.assertIn("free disk", self.record()["reason"])

    def test_nothing_is_downloaded_when_hugging_face_is_silent(self):
        first_run.hf.repo_size.side_effect = lambda *_a, **_k: 0
        self.first.run()
        self.assertEqual(self.downloads.started, [])
        self.assertIn("did not answer", self.record()["reason"])

    def test_a_load_the_app_refuses_leaves_the_model_downloaded(self):
        self.downloads.complete = True
        self.controller.answer = (409, {"error": "stop the terminal stack"
                                             " before switching"})
        self.first.run()
        self.assertEqual(self.first.state()["phase"], "downloaded")
        self.assertEqual(self.record()["outcome"], "downloaded")
        self.assertIn("terminal stack", self.record()["reason"])

    def test_the_state_reports_the_download(self):
        self.first.model = MID
        self.first._show("downloading", MID)
        self.downloads.live = {MID}
        state = self.first.state()
        self.assertEqual(state["phase"], "downloading")
        self.assertEqual((state["bytes"], state["total"]), (5 * GB, 10 * GB))
        self.assertTrue(state["paused"])


if __name__ == "__main__":
    unittest.main()
