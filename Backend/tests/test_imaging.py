"""The image service with a stand-in worker: queue, cancellation, crash
recovery, memory decisions, persistence. No model is downloaded or loaded —
Backend/tests/mock_mflux_worker.py speaks the worker protocol."""
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from local_llm import hf, image_memory, image_models, imaging
from local_llm.config import Config
from local_llm.imaging import (ACTIVE_STATES, CANCELLED, COMPLETED, FAILED, INTERRUPTED,
                               QUEUED, RequestError, ImageService)
from local_llm.mflux_runtime import PINNED_VERSION, _stamp

HERE = Path(__file__).resolve().parent
MOCK = HERE / "mock_mflux_worker.py"
REPO = "black-forest-labs/FLUX.2-klein-4B"
REV = image_models.REGISTRY["flux2-klein-4b"].repos[0].revision


def wait_until(predicate, timeout=15.0, what="condition"):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


class ServiceCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="mlx-images-test-"))
        self.home = self.tmp / "home"
        self.hub = self.tmp / "hub"
        self.hub.mkdir()
        self._env = {k: os.environ.get(k) for k in ("MLX_STACK_HOME", "HF_HUB_CACHE",
                                                     "MOCK_WORKER_BEHAVIOR")}
        os.environ["MLX_STACK_HOME"] = str(self.home)
        os.environ["HF_HUB_CACHE"] = str(self.hub)
        os.environ["MOCK_WORKER_BEHAVIOR"] = "normal"
        self.control = self.tmp / "mock-control.json"     # the mock's reported clock
        os.environ["MOCK_CONTROL"] = str(self.control)
        self._info = hf._repo_info
        hf._repo_info = lambda *a, **k: None          # no network in tests
        self.cfg = Config.from_env()
        venv = self.home / "runtimes" / "mflux" / "venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "python").symlink_to(sys.executable)
        (venv.parent / "state.json").write_text(json.dumps(
            {"status": "installed", "version": PINNED_VERSION, "stamp": _stamp()}))
        self.unloads = 0
        self.llm = {"active": False, "reclaimable_bytes": 0, "reserve_bytes": 0}
        self.mem = {"total": 128 * 1024 ** 3, "available": 100 * 1024 ** 3}

        def unload():
            # what a real unload does: the memory the text models held is free again
            self.unloads += 1
            self.mem["available"] += self.llm["reclaimable_bytes"]
            self.llm.update(reclaimable_bytes=0, reserve_bytes=0)

        self.service = ImageService(self.cfg, llm_state=lambda: dict(self.llm),
                                    unload_llm=unload)
        self.service.worker.script = MOCK
        self.download("flux2-klein-4b", {"transformer/diffusion_pytorch_model.safetensors": 7_750_000_000,
                                         "text_encoder/model.safetensors": 8_050_000_000,
                                         "vae/diffusion_pytorch_model.safetensors": 170_000_000,
                                         "tokenizer/tokenizer.json": 2_000_000})
        self.download("z-image-turbo", {"transformer/diffusion_pytorch_model.safetensors": 24_620_000_000,
                                        "text_encoder/model.safetensors": 8_050_000_000,
                                        "vae/diffusion_pytorch_model.safetensors": 170_000_000})
        self.download("seedvr2-3b", {"ema_vae_fp16.safetensors": 500_000_000,
                                     "seedvr2_ema_3b_fp16.safetensors": 6_800_000_000})
        self.big_memory()

    def tearDown(self):
        self.service.stop()
        hf._repo_info = self._info
        os.environ.pop("MOCK_CONTROL", None)
        for name, value in self._env.items():     # restore what other suites set
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        shutil.rmtree(self.tmp, ignore_errors=True)

    def big_memory(self, total=None, available=None):
        if total is not None:
            self.mem["total"] = total
        if available is not None:
            self.mem["available"] = available
        imaging.psutil.virtual_memory = lambda: SimpleNamespace(
            **self.mem, used=self.mem["total"] - self.mem["available"], percent=0.0,
            free=self.mem["available"], active=0, inactive=0, buffers=0, shared=0, slab=0)

    def available(self, available):
        self.mem["available"] = available

    def download(self, key, files, repo=None, revision=None):
        model = image_models.REGISTRY[key]
        repo = repo or model.repos[0].repo
        revision = revision or model.repos[0].revision
        snap = self.hub / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
        for name, size in files.items():
            path = snap / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:
                f.truncate(size)          # sparse: the real size, no disk space
        return snap

    def job(self, **payload):
        base = {"model": "flux2-klein-4b", "prompt": "a puffin on a cliff",
                "unload_llm": True}
        base.update(payload)
        return self.service.create(base, source="test")

    def state(self, job_id):
        return self.service.get(job_id)["state"]

    def reference(self, color=(200, 50, 50)):
        from PIL import Image
        buf = __import__("io").BytesIO()
        Image.new("RGB", (64, 48), color).save(buf, format="PNG")
        return self.service.store.save_image(buf.getvalue(), 1_000_000)


class CatalogTests(ServiceCase):
    def test_catalog_rows_carry_capabilities_and_runtime(self):
        rows = {r["id"]: r for r in self.service.catalog()["models"]}
        klein = rows["flux2-klein-4b"]
        self.assertEqual(klein["runtime"], "mflux")
        self.assertEqual(klein["modality"], "image")
        for capability in ("image_generation", "image_editing", "multi_image_editing", "lora"):
            self.assertIn(capability, klein["capabilities"])
        self.assertNotIn("inpainting", klein["capabilities"])
        self.assertNotIn("negative_prompt_true", klein)
        self.assertFalse(klein["negative_prompt"])
        self.assertTrue(klein["downloaded"])
        self.assertEqual(klein["license"], "apache-2.0")
        self.assertFalse(klein["gated"])
        self.assertTrue(rows["dev-fill"]["mask"])
        self.assertEqual(rows["qwen-image-edit"]["references"], 3)
        self.assertEqual(rows["flux3-image-klein"]["references"], 10)
        self.assertIn("upscaling", rows["seedvr2-3b"]["capabilities"])
        self.assertNotIn("image_generation", rows["seedvr2-3b"]["capabilities"])
        self.assertFalse(rows["flux3-image-klein"]["downloaded"])

    def test_text_capabilities_never_leak_into_image_models(self):
        for model in image_models.UPSTREAM:
            self.assertNotIn("text_generation", image_models.capabilities(model))

    def test_registry_resolves_aliases_and_repositories(self):
        self.assertEqual(image_models.resolve("klein-4b").key, "flux2-klein-4b")
        self.assertEqual(image_models.resolve(REPO).key, "flux2-klein-4b")
        self.assertEqual(image_models.resolve("flux3").key, "flux3-image-klein")
        self.assertIsNone(image_models.resolve("org/unknown-model"))
        self.assertIsNone(image_models.resolve(""))
        self.assertIsNone(image_models.resolve(None))

    def test_custom_checkpoint_takes_its_base_capabilities(self):
        model = image_models.add_custom(self.home, "z-image-turbo", "my-zimage",
                                        repo="someone/Z-Image-Turbo-mflux-4bit",
                                        stored_quantize=4)
        self.assertEqual(model.source, "community")
        self.assertEqual(model.stored_quantize, 4)
        self.assertEqual(image_models.capabilities(model),
                         image_models.capabilities(image_models.REGISTRY["z-image-turbo"]))
        self.assertEqual([m.key for m in image_models.load_custom(self.home)], ["my-zimage"])
        with self.assertRaises(ValueError):
            image_models.add_custom(self.home, "not-a-model", "x", repo="a/b")
        with self.assertRaises(ValueError):
            image_models.add_custom(self.home, "z-image-turbo", "z-image-turbo", repo="a/b")
        with self.assertRaises(ValueError):
            image_models.add_custom(self.home, "z-image-turbo", "both", repo="a/b",
                                    path=str(self.home))
        with self.assertRaises(ValueError):
            image_models.add_custom(self.home, "z-image-turbo", "bad", path="/nonexistent")
        self.assertTrue(image_models.remove_custom(self.home, "my-zimage"))
        self.assertEqual(image_models.load_custom(self.home), [])

    def test_download_without_a_ui_callback(self):
        """The widget builds the service with no on_change; the Download button
        must still start a download instead of dying on the missing callback."""
        service = ImageService(self.cfg)
        spawned = []
        service.downloads._spawn = lambda key, model: spawned.append(key)
        status, _body = service.downloads.start(image_models.REGISTRY["z-image-turbo"])
        self.assertEqual(status, 202)
        self.assertEqual(spawned, ["z-image-turbo"])
        service.downloads.on_change()  # a completed download notifies the same way


class ValidationTests(ServiceCase):
    def test_request_errors_name_the_problem(self):
        cases = [
            ({"model": "nope", "prompt": "x"}, "unknown image model", 404),
            ({"model": "flux2-klein-4b"}, "prompt is required", 400),
            ({"model": "flux2-klein-4b", "prompt": " "}, "prompt is required", 400),
            ({"model": "flux2-klein-4b", "prompt": "x", "width": 1000}, "multiple of 16", 400),
            ({"model": "flux2-klein-4b", "prompt": "x", "steps": 0}, "steps", 400),
            ({"model": "flux2-klein-4b", "prompt": "x", "guidance": 3}, "guidance-distilled", 400),
            ({"model": "flux2-klein-4b", "prompt": "x", "negative_prompt": "blurry"},
             "no negative branch", 400),
            ({"model": "flux2-klein-4b", "prompt": "x", "quantize": 7}, "quantize", 400),
            ({"model": "flux2-klein-4b", "prompt": "x", "fp16": True, "model_path": "/etc"},
             "unsupported fields", 400),
            ({"model": "z-image-turbo", "prompt": "x", "images": ["job:00000000000000000000"]},
             "unknown image reference", 404),
            ({"model": "flux2-klein-4b", "prompt": "x", "images": ["../../etc/passwd"]},
             "unknown image reference", 404),
            ({"model": "flux2-klein-4b", "prompt": "x", "variant": "fill"},
             "no fill variant", 400),
            ({"model": "flux2-klein-4b", "prompt": "x", "scale": 2}, "not an upscaler", 400),
            ({"model": "flux2-klein-4b", "prompt": "x", "controlnet_strength": 1},
             "takes no controlnet_strength", 400),
        ]
        for payload, message, status in cases:
            with self.subTest(payload=payload):
                with self.assertRaises(RequestError) as caught:
                    self.service.create(payload)
                self.assertEqual(caught.exception.status, status)
                self.assertIn(message, str(caught.exception))

    def test_reference_counts_follow_the_model(self):
        a, _path_a = self.reference()
        b, _path_b = self.reference((10, 10, 10))
        with self.assertRaises(RequestError) as caught:
            self.job(model="dev-kontext", images=[a, b])
        self.assertIn("one reference image", str(caught.exception))
        eleven = [self.reference()[0] for _ in range(11)]
        with self.assertRaises(RequestError) as caught:
            self.job(images=eleven)
        self.assertIn("at most 10", str(caught.exception))
        with self.assertRaises(RequestError) as caught:
            self.job(model="flux3-image-klein", images=eleven[:10])
        self.assertIn("not downloaded", str(caught.exception))
        with self.assertRaises(RequestError) as caught:
            self.job(model="flux2-klein-4b", images=[a], mask=a)
        self.assertIn("does not support masks", str(caught.exception))

    def test_upscale_takes_scale_not_size(self):
        image, _path = self.reference()
        resolve = ((), self.service.store.resolve)

        def check(payload):
            return imaging.validate(payload, self.home, self.service.settings, *resolve)

        spec = check({"model": "seedvr2-3b", "prompt": "x", "images": [image]})
        self.assertEqual(spec.variant, "upscale")
        self.assertEqual(spec.scale, 2.0)
        self.assertEqual(spec.paths["images"], [str(_path.resolve())])
        with self.assertRaises(RequestError):
            check({"model": "seedvr2-3b", "prompt": "x", "images": [image], "width": 2048})
        with self.assertRaises(RequestError):
            check({"model": "seedvr2-3b", "prompt": "x"})
        with self.assertRaises(RequestError):
            check({"model": "seedvr2-3b", "prompt": "x", "images": [image], "scale": 9})

    def test_seeds_are_random_unless_given(self):
        first = imaging.validate({"model": "flux2-klein-4b", "prompt": "x"}, self.home,
                                 self.service.settings)
        second = imaging.validate({"model": "flux2-klein-4b", "prompt": "x"}, self.home,
                                  self.service.settings)
        self.assertNotEqual(first.seed, second.seed)
        self.assertEqual(imaging.validate({"model": "flux2-klein-4b", "prompt": "x", "seed": 7},
                                          self.home, self.service.settings).seed, 7)


class QueueTests(ServiceCase):
    def test_job_runs_and_persists_its_metadata(self):
        job = self.job(seed=42, steps=4, width=512, height=512)
        wait_until(lambda: self.state(job["id"]) == COMPLETED, what="completion")
        done = self.service.get(job["id"])
        self.assertEqual(done["width"], 64)
        self.assertTrue((self.service.store.root / done["output"]).is_file())
        self.assertTrue((self.service.store.root / done["thumbnail"]).is_file())
        self.assertEqual(done["timing"]["steps"], 4)
        self.assertEqual(done["memory"]["peak_bytes"], 6000)
        self.assertFalse(done["memory"]["estimated"])
        self.assertEqual(done["runtime"], "mflux 0.24.0-test")
        self.assertEqual(done["revision"], REV)
        self.assertNotIn("paths", self.service.public(done))
        record = json.loads((self.service.store.meta / f"{job['id']}.json").read_text())
        self.assertNotIn("events", record)
        self.assertEqual(record["params"]["seed"], 42)
        stages = [e["event"] for e in done["events"]]
        self.assertIn("progress", stages)
        self.assertEqual(done["progress"]["step"], 4)
        # the measurement feeds later estimates and the rating's speed
        self.assertTrue(self.service.measured(image_models.REGISTRY["flux2-klein-4b"], 4))
        # 0.2 s / 4 steps at 512×512 = 0.2 s per step at 1024×1024 (the
        # reference size); 4B × 0.45 s = 1.8 s estimated, so plausible
        self.assertAlmostEqual(self.service.measured_sps(image_models.REGISTRY["flux2-klein-4b"]), 0.2)
        rating = next(r for r in self.service.catalog()["models"] if r["id"] == "flux2-klein-4b")
        self.assertTrue(rating["rating"]["measured"])
        self.assertAlmostEqual(rating["rating"]["est_seconds"], 0.8, places=1)

    def test_the_fastest_calm_run_sets_the_measured_speed(self):
        model = image_models.REGISTRY["flux2-klein-4b"]
        first = self.job(steps=4)
        wait_until(lambda: self.state(first["id"]) == COMPLETED, what="first")
        self.assertAlmostEqual(self.service.measured_sps(model), 0.05)

        def run(**payload):
            job = self.job(**payload)
            wait_until(lambda: self.state(job["id"]) == COMPLETED, what=job["id"])
            return self.service.get(job["id"])

        # a busy machine: the same work reports 12× slower at 1536² — the calm run stays
        self.control.write_text(json.dumps({"slow_factor": 12}))
        busy = run(steps=3, width=1536, height=1536)
        self.assertAlmostEqual(busy["timing"]["seconds_per_step"], 0.8)      # 2.4 s / 3 steps
        self.assertAlmostEqual(self.service.measured_sps(model), 0.05)
        # a contended run: 30× slower than the chip estimate (4B × 0.45 s) —
        # ignored for the rating, though the job keeps its own timing
        self.control.write_text(json.dumps({"slow_factor": 150}))
        contended = run(steps=4)
        self.assertAlmostEqual(contended["timing"]["seconds_per_step"], 7.5)
        self.assertAlmostEqual(self.service.measured_sps(model), 0.05)
        # a genuinely faster run wins
        self.control.write_text(json.dumps({"slow_factor": 0.5}))
        run(steps=4)
        self.assertAlmostEqual(self.service.measured_sps(model), 0.025)

    def test_jobs_run_one_at_a_time_in_order(self):
        jobs = [self.job(prompt=f"job {i}") for i in range(3)]
        # the first may already have left the queue by now
        self.assertIn(self.service.position(jobs[2]["id"]), (1, 2))
        self.assertIsNone(self.service.position("0" * 20))
        wait_until(lambda: all(self.state(j["id"]) == COMPLETED for j in jobs),
                   what="all jobs")
        created = sorted(self.service.store.all(), key=lambda r: r["created"])
        starts = [r["timing"]["generation_seconds"] for r in created]
        self.assertEqual(len(starts), 3)
        self.assertLessEqual(self.service.list_jobs()["active"], 1)

    def test_cancel_a_queued_job(self):
        os.environ["MOCK_WORKER_BEHAVIOR"] = "slow"
        self.service.settings["queue_timeout"] = 3600
        first = self.job(prompt="first", steps=3)
        wait_until(lambda: self.state(first["id"]) in ACTIVE_STATES, what="start")
        second = self.job(prompt="second")
        self.assertEqual(self.state(second["id"]), QUEUED)
        result = self.service.cancel(second["id"])
        self.assertEqual(result["state"], CANCELLED)
        wait_until(lambda: self.state(first["id"]) == COMPLETED, what="first job")
        self.assertEqual(self.state(second["id"]), CANCELLED)
        self.assertIsNone(self.service.get(second["id"])["output"])

    def test_cancel_an_active_job_keeps_the_model_loaded(self):
        os.environ["MOCK_WORKER_BEHAVIOR"] = "slow"
        job = self.job(steps=20)
        wait_until(lambda: self.service.get(job["id"])["progress"]["step"] >= 2,
                   what="progress")
        pid = self.service.worker.proc.pid
        self.service.cancel(job["id"])
        wait_until(lambda: self.state(job["id"]) == CANCELLED, what="cancellation")
        self.assertTrue(self.service.worker.alive())
        self.assertEqual(self.service.worker.proc.pid, pid)
        self.assertIsNotNone(self.service.loaded)
        again = self.job()
        wait_until(lambda: self.state(again["id"]) == COMPLETED, what="second job")
        self.assertEqual(self.service.worker.proc.pid, pid)  # no reload

    def test_cancel_a_worker_that_ignores_it_unloads_the_model(self):
        os.environ["MOCK_WORKER_BEHAVIOR"] = "hang"
        self.service.settings["cancel_grace_seconds"] = 1
        job = self.job()
        wait_until(lambda: self.state(job["id"]) == "encoding_prompt", what="start")
        self.service.cancel(job["id"])
        wait_until(lambda: self.state(job["id"]) == CANCELLED, what="cancellation")
        self.assertFalse(self.service.worker.alive())
        self.assertIsNone(self.service.loaded)
        self.assertIn("unloaded", self.service.get(job["id"])["error"])
        os.environ["MOCK_WORKER_BEHAVIOR"] = "normal"
        nxt = self.job()
        wait_until(lambda: self.state(nxt["id"]) == COMPLETED, what="next job")

    def test_worker_crash_fails_the_job_and_the_queue_recovers(self):
        os.environ["MOCK_WORKER_BEHAVIOR"] = "crash"
        first = self.job()
        second = self.job()
        wait_until(lambda: self.state(first["id"]) == FAILED, what="failure")
        failed = self.service.get(first["id"])
        self.assertEqual(failed["error_kind"], "worker_died")
        self.assertIn("status 9", failed["error"])
        os.environ["MOCK_WORKER_BEHAVIOR"] = "normal"
        wait_until(lambda: self.state(second["id"]) == COMPLETED, what="recovery")

    def test_out_of_memory_is_reported_as_such(self):
        os.environ["MOCK_WORKER_BEHAVIOR"] = "fail_memory"
        job = self.job()
        wait_until(lambda: self.state(job["id"]) == FAILED, what="failure")
        self.assertEqual(self.service.get(job["id"])["error_kind"], "memory")

    def test_generation_timeout_ends_the_worker(self):
        os.environ["MOCK_WORKER_BEHAVIOR"] = "hang"
        self.service.settings["generation_timeout"] = 2
        job = self.job()
        wait_until(lambda: self.state(job["id"]) == FAILED, what="timeout")
        failed = self.service.get(job["id"])
        self.assertEqual(failed["error_kind"], "timeout")
        self.assertFalse(self.service.worker.alive())

    def test_queue_timeout_fails_jobs_that_never_ran(self):
        self.service.settings["queue_timeout"] = 1
        os.environ["MOCK_WORKER_BEHAVIOR"] = "slow"
        first = self.job(steps=2)
        second = self.job()
        second["created"] -= 5                     # it has been waiting for long
        wait_until(lambda: self.state(first["id"]) == COMPLETED, what="first job")
        wait_until(lambda: self.state(second["id"]) == FAILED, what="timeout")
        self.assertEqual(self.service.get(second["id"])["error_kind"], "timeout")

    def test_reorder_moves_a_queued_job(self):
        self.service.settings["queue_timeout"] = 3600
        os.environ["MOCK_WORKER_BEHAVIOR"] = "slow"
        jobs = [self.job(prompt=f"j{i}", steps=3) for i in range(3)]
        wait_until(lambda: self.state(jobs[0]["id"]) in ACTIVE_STATES, what="start")
        moved = self.service.reorder(jobs[2]["id"], "up")
        self.assertEqual(moved["queue_position"], 0)
        with self.assertRaises(RequestError):
            self.service.reorder(jobs[0]["id"], "up")     # active: not reorderable
        with self.assertRaises(RequestError):
            self.service.reorder(jobs[1]["id"], "sideways")

    def test_unfinished_jobs_come_back_as_interrupted(self):
        record = {"id": "a" * 20, "created": time.time(), "state": "generating", "params": {},
                  "events": [], "seq": 0, "progress": {}}
        self.service.store.save(record)
        self.service.stop()
        revived = ImageService(self.cfg, llm_state=lambda: dict(self.llm))
        revived.worker.script = MOCK
        try:
            job = revived.get("a" * 20)
            self.assertEqual(job["state"], INTERRUPTED)
            self.assertEqual(job["error_kind"], "interrupted")
            time.sleep(0.3)
            self.assertEqual(revived.get("a" * 20)["state"], INTERRUPTED)  # never restarted
        finally:
            revived.stop()

    def test_switching_models_restarts_the_worker(self):
        first = self.job()
        wait_until(lambda: self.state(first["id"]) == COMPLETED, what="first")
        pid = self.service.worker.proc.pid
        second = self.job(model="z-image-turbo", quantize=8)
        wait_until(lambda: self.state(second["id"]) == COMPLETED, what="second")
        self.assertNotEqual(self.service.worker.proc.pid, pid)
        self.assertEqual(self.service.loaded["key"], "z-image-turbo")
        self.assertEqual(self.service.loaded["quantize"], 8)

    def test_a_missing_runtime_is_an_actionable_error(self):
        self.service.runtime.state = {"status": "error", "version": None, "stamp": None,
                                      "error": "uv sync exited with status 1"}
        job = self.job()
        wait_until(lambda: self.state(job["id"]) == FAILED, what="failure")
        failed = self.service.get(job["id"])
        self.assertEqual(failed["error_kind"], "runtime_missing")
        self.assertIn("uv sync exited", failed["error"])

    def test_storage_limits_prune_the_oldest_generations(self):
        jobs = [self.job(prompt=f"p{i}") for i in range(4)]
        wait_until(lambda: all(self.state(j["id"]) == COMPLETED for j in jobs), what="all")
        self.service.settings.update(history_limit_mb=0, history_retention_days=0)
        self.assertEqual(self.service.prune_history(), 0)
        # each output is ~90 bytes: one job enlarged past the limit goes first
        self.service.settings["history_limit_mb"] = 1
        first = self.service.get(jobs[0]["id"])
        (self.service.store.root / first["output"]).write_bytes(b"x" * 1_200_000)
        self.assertEqual(self.service.prune_history(), 1)         # the 1.2 MB one alone
        self.assertIsNone(self.service.get(jobs[0]["id"]))
        self.assertTrue(all(self.service.get(j["id"]) for j in jobs[1:]))
        oldest = jobs[1]
        self.service.get(oldest["id"])["created"] -= 40 * 86400
        self.service.settings.update(history_limit_mb=0, history_retention_days=30)
        self.assertEqual(self.service.prune_history(), 1)
        self.assertIsNone(self.service.get(oldest["id"]))
        self.service.settings.update(history=False)
        self.service.prune_history()
        self.assertEqual([j["id"] for j in self.service.list_jobs()["jobs"]], [jobs[3]["id"]])

    def test_history_can_be_deleted_and_cleared(self):
        job = self.job()
        wait_until(lambda: self.state(job["id"]) == COMPLETED, what="completion")
        path = self.service.store.root / self.service.get(job["id"])["output"]
        self.assertTrue(path.is_file())
        self.assertEqual(self.service.clear_history(), 1)
        self.assertFalse(path.exists())
        self.assertEqual(self.service.list_jobs()["total"], 0)


class MemoryTests(ServiceCase):
    def test_refuses_a_load_that_does_not_fit(self):
        self.big_memory(total=16 * 1024 ** 3, available=2 * 1024 ** 3)
        with self.assertRaises(RequestError) as caught:
            self.job()
        self.assertEqual(caught.exception.status, 409)
        self.assertEqual(caught.exception.code, "memory_budget")

    def test_exclusive_policy_unloads_the_text_model_only_when_approved(self):
        self.big_memory(total=48 * 1024 ** 3, available=6 * 1024 ** 3)
        self.llm.update(reclaimable_bytes=20 * 1024 ** 3)
        self.service.settings["policy"] = "exclusive"
        with self.assertRaises(RequestError) as caught:
            self.service.create({"model": "flux2-klein-4b", "prompt": "x"})
        self.assertIn("approve unloading", str(caught.exception))
        self.assertEqual(self.unloads, 0)
        job = self.job(quantize=4)
        wait_until(lambda: self.state(job["id"]) == COMPLETED, what="completion")
        self.assertEqual(self.unloads, 1)
        self.assertTrue(self.service.get(job["id"])["approved_unload"])

    def test_never_unloads_while_a_text_request_is_in_flight(self):
        self.big_memory(total=48 * 1024 ** 3, available=6 * 1024 ** 3)
        self.llm.update(reclaimable_bytes=20 * 1024 ** 3, active=True)
        self.service.settings["policy"] = "exclusive"
        with self.assertRaises(RequestError) as caught:
            self.job()
        self.assertIn("answering a request", str(caught.exception))
        self.assertEqual(self.unloads, 0)

    def test_manual_policy_needs_an_explicit_force(self):
        self.big_memory(total=16 * 1024 ** 3, available=2 * 1024 ** 3)
        self.service.settings["policy"] = "manual"
        with self.assertRaises(RequestError) as caught:
            self.job()
        self.assertEqual(caught.exception.status, 422)
        self.assertIn("manual confirmation", str(caught.exception))
        job = self.job(force=True)
        wait_until(lambda: self.state(job["id"]) == COMPLETED, what="completion")

    def test_a_loaded_model_only_needs_the_overhead(self):
        self.available(60 * 1024 ** 3)
        first = self.job()
        wait_until(lambda: self.state(first["id"]) == COMPLETED, what="first")
        self.available(20 * 1024 ** 3)               # the weights are already resident
        second = self.job()
        wait_until(lambda: self.state(second["id"]) == COMPLETED, what="second")

    def test_estimate_endpoint_reports_estimate_and_decision(self):
        spec = imaging.validate({"model": "flux2-klein-4b", "prompt": "x"}, self.home,
                                self.service.settings)
        est, decision = self.service.plan(spec)
        self.assertTrue(decision.allowed)
        self.assertGreater(est.load_peak_bytes, est.resident_bytes)   # quantized on the fly
        self.assertEqual(est.quantize, 4)
        self.assertTrue(est.estimated)


if __name__ == "__main__":
    unittest.main()
