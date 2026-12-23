"""Launch settings: what the app's form may save, and the clamps that keep
a model inside this machine's RAM."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from local_llm import hf, widget
from local_llm.config import launch_settings_from

GB = 1024**3
VALID = {"max_ctx": 110_000, "prompt_cache_bytes": 16 * GB, "kv_bits": 0,
         "kv_group_size": 64, "load_timeout": 900, "client_timeout": 1800,
         "temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
         "max_tokens": 32768, "gguf_engine": "llama.cpp"}


class LaunchSettingsTests(unittest.TestCase):
    def test_the_forms_values_round_trip(self):
        self.assertEqual(launch_settings_from(VALID), VALID)
        self.assertEqual(launch_settings_from({**VALID, "top_k": "40"})["top_k"], 40)
        self.assertIsInstance(launch_settings_from(VALID)["top_p"], float)
        self.assertEqual(launch_settings_from({**VALID, "gguf_engine": "phollama"})["gguf_engine"],
                         "phollama")

    def test_each_limit_names_itself(self):
        cases = [
            ("temperature", 1.5, "temperature must be between 0 and 1"),
            ("top_p", -0.1, "top-p and min-p must be between 0 and 1"),
            ("min_p", 2, "top-p and min-p must be between 0 and 1"),
            ("top_k", 4096, "top-k must be between 0 and 1024"),
            ("max_tokens", 128, "max tokens must be between 256 and 262144"),
            ("kv_bits", 7, "KV bits must be 0, 4 or 8"),
            ("kv_group_size", 8, "KV group size must be between 16 and 1024"),
            ("load_timeout", 0, "timeouts must be positive"),
            ("client_timeout", -5, "timeouts must be positive"),
            ("max_ctx", 1024, "context must be between 4K and 262K tokens"),
            ("prompt_cache_bytes", -1, "prompt cache must be between 0 and 512 GB"),
            ("gguf_engine", "vllm", "engine must be llama.cpp or phollama"),
        ]
        for name, value, message in cases:
            with self.subTest(setting=name):
                with self.assertRaises(ValueError) as caught:
                    launch_settings_from({**VALID, name: value})
                self.assertEqual(str(caught.exception), message)

    def test_a_missing_or_non_numeric_value_is_reported(self):
        for payload in ({**VALID, "top_k": "many"}, {k: v for k, v in VALID.items()
                                                     if k != "max_tokens"}, None):
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "expected all model launch settings"):
                    launch_settings_from(payload)


class ClampTests(unittest.TestCase):
    def setUp(self):
        self.kv = 1024                      # bytes per token
        self.available = 100 * GB
        self.weights = 50 * GB
        patches = [
            patch.object(hf.psutil, "virtual_memory",
                         lambda: SimpleNamespace(available=self.available)),
            patch.object(hf, "model_disk_bytes", lambda *_: self.weights),
            patch.object(hf, "model_kv_per_token", lambda *_: self.kv),
            patch.object(hf, "model_ctx", lambda *_: 262_144),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.cfg = SimpleNamespace(hf_hub=Path("hub"))

    def test_saving_refuses_a_model_without_room_for_a_4k_context(self):
        # 52G available - a 10% reserve - 50G weights: no room for a cache
        self.available = 52 * GB
        clamped = widget._safe_model_settings(self.cfg, "org/model", VALID)
        self.assertEqual((clamped["prompt_cache_bytes"], clamped["max_ctx"]), (0, 4096))
        with self.assertRaisesRegex(ValueError, "not enough available RAM"):
            widget._safe_model_settings(self.cfg, "org/model", VALID, strict=True)

    def test_evicting_another_model_frees_its_weights_a_reload_only_lends_its_own(self):
        with patch.object(widget, "_reclaimable_model_bytes", return_value=70 * GB), \
                patch.object(hf, "model_disk_bytes", return_value=20 * GB):
            self.assertEqual(widget._unload_headroom(self.cfg, "org/next", "org/loaded"),
                             (70 * GB, 70 * GB))
            self.assertEqual(widget._unload_headroom(self.cfg, "org/loaded", "org/loaded"),
                             (0, 20 * GB))

    def test_an_app_launch_clamps_against_what_the_previous_model_frees(self):
        # Loading medgemma over a resident model used to clamp max_ctx with
        # the old model's weights still counted: the server then enforced a
        # 4228-token KV budget while the form had forecast ~65K.
        import tempfile
        import threading
        cfg = SimpleNamespace(hf_hub=Path("hub"), mlx_port=19797,
                              model_settings=lambda _m: dict(VALID),
                              model_environment=lambda _m, _v: {})
        controller = widget.StackController.__new__(widget.StackController)
        controller.cfg = cfg
        controller.models = ["org/next"]
        controller.downloads = None
        controller.proc = None
        controller.current = None
        controller.before_start = None
        controller.lock = threading.Lock()
        seen = {}

        def fake_safe(_cfg, _model, values, reclaimable_bytes=0, strict=False):
            seen["reclaim"] = reclaimable_bytes
            return dict(values)

        with tempfile.TemporaryDirectory() as home:
            controller.state_path = Path(home) / "controller.json"
            with patch.object(widget, "_main_model", return_value="org/loaded"), \
                    patch.object(widget, "_unload_headroom",
                                 return_value=(70 * GB, 70 * GB)), \
                    patch.object(widget, "_safe_model_settings", side_effect=fake_safe), \
                    patch.object(widget.subprocess, "Popen") as popen, \
                    patch.object(widget.monitor, "port_ok", return_value=False):
                popen.return_value.pid = 4242
                status, _body = controller.start("org/next", config_write_consent=True)
            self.assertEqual(status, 202)
            self.assertEqual(seen["reclaim"], 70 * GB)
            # the ownership record lets the next app run adopt this stack back
            record = json.loads(controller.state_path.read_text())
            self.assertEqual((record["pid"], record["model"]), (4242, "org/next"))
            self.assertEqual(len(record["run"]), 32)


class StackAdoptionTests(unittest.TestCase):
    """An app relaunch must not strand the model it launched: the orphaned
    serve process (PPID 1) is adopted back, a terminal stack is not."""

    def setUp(self):
        import shutil
        import tempfile
        self.home = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.home, True)
        self.cfg = SimpleNamespace(home=self.home, hf_hub=Path("hub"),
                                   deleted_path=self.home / "deleted-models.json",
                                   mlx_port=19797)

    def _fake_process(self, cmdline, alive=True):
        return SimpleNamespace(cmdline=lambda: cmdline,
                               ppid=lambda: 1,        # an orphan: launchd adopted it
                               is_running=lambda: alive,
                               status=lambda: "running",
                               terminate=lambda: None,
                               wait=lambda timeout=None: None)

    def test_an_orphaned_app_stack_is_adopted_and_stoppable(self):
        (self.home / "controller.json").write_text('{"pid": 4242, "model": "org/a"}')
        fake = self._fake_process(["python", "-m", "local_llm", "serve",
                                   "org/a", "--approve-configs"])
        with patch.object(widget.psutil, "Process", return_value=fake):
            controller = widget.StackController(self.cfg)
            self.assertEqual(controller.current, "org/a")
            self.assertTrue(controller.running)
            self.assertTrue(controller.can_switch)
            status, _body = controller.stop_model()
        self.assertEqual(status, 200)
        self.assertFalse((self.home / "controller.json").exists())

    def test_foreign_or_dead_processes_are_not_adopted(self):
        (self.home / "controller.json").write_text('{"pid": 4242, "model": "org/a"}')
        foreign = self._fake_process(["python", "-m", "http.server"])
        with patch.object(widget.psutil, "Process", return_value=foreign), \
                patch.object(widget.psutil, "process_iter", return_value=[]):
            controller = widget.StackController(self.cfg)
            self.assertIsNone(controller.proc)
        dead = self._fake_process(["python", "-m", "local_llm", "serve", "org/a"],
                                  alive=False)
        with patch.object(widget.psutil, "Process", return_value=dead), \
                patch.object(widget.psutil, "process_iter", return_value=[]):
            controller = widget.StackController(self.cfg)
            self.assertIsNone(controller.proc)
        # no record at all: a terminal stack stays untouched
        (self.home / "controller.json").unlink()
        with patch.object(widget.psutil, "process_iter", return_value=[]):
            controller = widget.StackController(self.cfg)
        self.assertIsNone(controller.proc)
        self.assertIsNone(controller.current)

    def test_a_recorded_serve_with_a_live_parent_is_never_adopted(self):
        # a second API instance sharing this home must not take over the
        # stack of the API instance that is still running it
        (self.home / "controller.json").write_text('{"pid": 4242, "model": "org/a"}')
        fake = self._fake_process(["python", "-m", "local_llm", "serve", "org/a"])
        fake.ppid = lambda: 86202
        with patch.object(widget.psutil, "Process", return_value=fake), \
                patch.object(widget.psutil, "process_iter", return_value=[]):
            controller = widget.StackController(self.cfg)
        self.assertIsNone(controller.proc)
        self.assertIsNone(controller.current)

    def _marked_process(self, pid=4343, model="org/a", marked=True):
        cmd = (["python", "-m", "local_llm", "serve", model]
               + (["--app-run", "abc"] if marked else []))
        return SimpleNamespace(pid=pid,
                               info={"pid": pid, "cmdline": cmd},
                               cmdline=lambda: cmd,
                               ppid=lambda: 1,      # an orphan: launchd adopted it
                               is_running=lambda: True,
                               status=lambda: "running")

    def test_a_marked_serve_is_adopted_even_without_a_record(self):
        fake = self._marked_process()
        with patch.object(widget.psutil, "process_iter", return_value=[fake]), \
                patch.object(widget.psutil, "Process", return_value=fake):
            controller = widget.StackController(self.cfg)
            self.assertEqual(controller.current, "org/a")
            self.assertTrue(controller.running)
            self.assertTrue(controller.can_switch)
        record = json.loads((self.home / "controller.json").read_text())
        self.assertEqual(record, {"pid": 4343, "model": "org/a"})

    def test_a_marked_serve_with_a_live_parent_is_never_adopted(self):
        # the stack of the running app, or of any other API instance, still
        # has its parent: taking it over would let this instance stop it
        fake = self._marked_process()
        fake.ppid = lambda: 86202
        with patch.object(widget.psutil, "process_iter", return_value=[fake]):
            controller = widget.StackController(self.cfg)
        self.assertIsNone(controller.proc)
        self.assertIsNone(controller.current)
        self.assertFalse((self.home / "controller.json").exists())

    def test_an_unmarked_serve_is_not_adopted_without_a_record(self):
        fake = self._marked_process(marked=False)
        with patch.object(widget.psutil, "process_iter", return_value=[fake]):
            controller = widget.StackController(self.cfg)
            self.assertIsNone(controller.proc)

    def test_a_stuck_serve_is_killed_after_the_grace_period(self):
        import subprocess
        path = self.home / "controller.json"
        path.write_text('{"pid": 4242, "model": "org/a"}')
        controller = widget.StackController.__new__(widget.StackController)
        controller.cfg = self.cfg
        controller.state_path = path
        controller.current = "org/a"
        calls = []
        controller.proc = SimpleNamespace(
            poll=lambda: None,
            terminate=lambda: calls.append("terminate"),
            kill=lambda: calls.append("kill"),
            wait=lambda timeout=None: None if calls.count("kill") else (
                _ for _ in ()).throw(subprocess.TimeoutExpired("serve", 10)))
        self.assertTrue(controller._stop())
        self.assertEqual(calls, ["terminate", "kill"])
        self.assertFalse(path.exists())

    def test_an_idle_api_never_erases_ownership_of_a_live_stack(self):
        path = self.home / "controller.json"
        path.write_text('{"pid": 4242, "model": "org/a"}')
        controller = widget.StackController.__new__(widget.StackController)
        controller.cfg = self.cfg
        controller.state_path = path
        controller.proc = None
        controller.current = None
        with patch.object(widget.monitor, "port_ok", return_value=True):
            self.assertTrue(controller._stop())
        self.assertTrue(path.exists())      # a live stack keeps its owner
        with patch.object(widget.monitor, "port_ok", return_value=False):
            self.assertTrue(controller._stop())
        self.assertFalse(path.exists())     # a free stack forgets it

    def test_can_switch_covers_owned_idle_and_external_stacks(self):
        controller = widget.StackController.__new__(widget.StackController)
        controller.cfg = self.cfg
        controller.current = None
        with patch.object(widget.monitor, "port_ok", return_value=False):
            controller.proc = None
            self.assertTrue(controller.can_switch)      # idle, port free
        with patch.object(widget.monitor, "port_ok", return_value=True):
            controller.proc = None
            self.assertFalse(controller.can_switch)     # external stack owns the port
            controller.proc = SimpleNamespace(poll=lambda: None)
            self.assertTrue(controller.can_switch)      # my own model is running


if __name__ == "__main__":
    unittest.main()
