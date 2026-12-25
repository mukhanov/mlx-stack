"""Models larger than memory: Phollama streams their experts from disk.
The table that names them, what a load keeps in RAM, the one quantization a
download fetches, the flags the server gets, and what the app is told."""
import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from local_llm import cli, hf, llamacpp, models, phollama, servers, widget
from local_llm.model_catalog import ModelCatalog

GB = 1024**3
MODEL = "org/model"
BIG = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"
SHARDS = [f"UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-0000{i}-of-00002.gguf"
          for i in (1, 2)]
EXPERTS = 135168        # what gguf() below gives its expert tensor
NO_REASON = patch.object(phollama, "unavailable", return_value=None)
CACHE = patch.object(phollama, "moe_cache_bytes", return_value=16 * GB)


def gguf(*tensors) -> bytes:
    """A GGUF v3 file holding `tensors` — (name, ggml type, dims) — and
    general.architecture = test."""
    def string(raw):
        return struct.pack("<Q", len(raw)) + raw
    out = io.BytesIO()
    out.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1))
    out.write(string(b"general.architecture") + struct.pack("<I", 8) + string(b"test"))
    for name, kind, dims in tensors:
        out.write(string(name.encode()) + struct.pack("<I", len(dims)))
        out.write(b"".join(struct.pack("<Q", d) for d in dims))
        out.write(struct.pack("<IQ", kind, 0))
    return out.getvalue()


def shard(pad_to=0) -> bytes:
    """One shard of a MoE: a small attention tensor and a large expert one."""
    data = gguf(("blk.0.attn_q.weight", 1, (4, 2)),                 # f16: 16 bytes
                ("blk.0.ffn_gate_exps.weight", 16, (8, 256, 256)))  # iq2_xxs: 135168
    return data + bytes(max(0, pad_to - len(data)))


class TempHub(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="mlx-stack-disk-test-"))
        self.addCleanup(os.system, f"rm -rf {self.home}")
        self.hub = self.home / "hub"
        self.cfg = SimpleNamespace(home=self.home, hf_hub=self.hub, hf_token=None,
                                   phollama="", small_model="org/small")

    def install(self, repo=MODEL, name="m-00001-of-00001.gguf", data=None):
        """A finished single-shard GGUF model in the cache."""
        folder = self.hub / ("models--" + repo.replace("/", "--")) / "snapshots" / "rev"
        folder.mkdir(parents=True)
        (folder / name).write_bytes(data if data is not None else shard(1_000_000))


class TableTests(unittest.TestCase):
    def test_a_disk_model_is_named_with_the_quantization_to_fetch(self):
        self.assertEqual(models.disk_quant(BIG), "UD-IQ2_XXS")
        self.assertIsNone(models.disk_quant(MODEL))

    def test_the_environment_adds_models_and_skips_what_is_not_one(self):
        env = {"OLLMLX_DISK_MODELS":
               f" {MODEL}:Q4_K_M , no-quant, org/repo:, {BIG}:UD-IQ1_S"}
        with patch.dict(os.environ, env):
            self.assertEqual(models.disk_quant(MODEL), "Q4_K_M")
            self.assertEqual(models.disk_quant(BIG), "UD-IQ1_S")     # overrides the table
            self.assertNotIn("no-quant", models.disk_models())
            self.assertNotIn("org/repo", models.disk_models())


class TensorTableTests(unittest.TestCase):
    def test_tensor_sizes_follow_the_block_table(self):
        path = Path(tempfile.mkdtemp(prefix="mlx-stack-disk-test-")) / "m.gguf"
        self.addCleanup(os.system, f"rm -rf {path.parent}")
        path.write_bytes(shard())
        self.assertEqual(llamacpp.gguf_tensor_bytes(path), [
            ("blk.0.attn_q.weight", 16), ("blk.0.ffn_gate_exps.weight", EXPERTS)])

    def test_a_type_nobody_knows_counts_a_byte_an_element_and_a_cut_file_is_nothing(self):
        path = Path(tempfile.mkdtemp(prefix="mlx-stack-disk-test-")) / "m.gguf"
        self.addCleanup(os.system, f"rm -rf {path.parent}")
        path.write_bytes(gguf(("token_embd.weight", 99, (10,))))
        self.assertEqual(llamacpp.gguf_tensor_bytes(path), [("token_embd.weight", 10)])
        path.write_bytes(gguf(("a.weight", 1, (4,)), ("b.weight", 1, (4,)))[:30])
        self.assertEqual(llamacpp.gguf_tensor_bytes(path), [])


class ResidentTests(TempHub):
    """What a load keeps in memory: weights — or, streamed, everything else."""

    def test_a_model_that_fits_takes_its_weights(self):
        self.install()
        with NO_REASON:
            self.assertEqual(hf.resident_bytes(self.hub, MODEL), 1_000_000)

    def test_a_disk_model_takes_what_is_not_an_expert_plus_the_cache(self):
        self.install()
        with patch.dict(models.DISK_MODELS, {MODEL: "Q4"}), CACHE, NO_REASON:
            resident = hf.resident_bytes(self.hub, MODEL)
        self.assertEqual(resident, 1_000_000 - EXPERTS + 16 * GB)

    def test_nothing_on_disk_takes_nothing(self):
        with CACHE, NO_REASON:
            self.assertEqual(hf.resident_bytes(self.hub, MODEL), 0)

    def test_the_context_budget_of_a_disk_model_does_not_pay_for_its_file(self):
        self.install()
        available = patch.object(hf.psutil, "virtual_memory",
                                 lambda: SimpleNamespace(available=100 * GB))
        with available, CACHE:
            with NO_REASON, patch.dict(models.DISK_MODELS, {MODEL: "Q4"}):
                streamed = hf.memory_cache_limit(self.hub, MODEL)
            with NO_REASON:
                whole = hf.memory_cache_limit(self.hub, MODEL)
        reserve = 10 * GB
        self.assertEqual(whole, 100 * GB - reserve - 1_000_000)
        self.assertEqual(streamed, 100 * GB - reserve - (1_000_000 - EXPERTS) - 16 * GB)
        self.assertGreater(streamed, 70 * GB)      # a 280 GiB file leaves room for a context


class OneQuantizationTests(unittest.TestCase):
    """Only the disk model's shards are fetched; the rest of the repository
    (every other quantization) is not."""

    def siblings(self):
        others = [f"UD-Q8_0/DeepSeek-V4.1-Flash-1214-UD-Q8_0-{n:05d}-of-00009.gguf"
                  for n in range(1, 10)]
        return [{"rfilename": name, "size": 46 * GB} for name in SHARDS + others] + [
            {"rfilename": "README.md", "size": 0}]

    def test_the_plan_names_the_quantizations_shards_and_their_size(self):
        info = {"siblings": self.siblings()}
        with patch.object(hf, "_repo_info", return_value=info):
            self.assertEqual(hf.disk_plan(BIG, None), (SHARDS, 92 * GB))
            self.assertIsNone(hf.disk_plan(MODEL, None))

    def test_nothing_listed_is_an_empty_plan_not_the_whole_repository(self):
        with patch.object(hf, "_repo_info", return_value=None):
            self.assertEqual(hf.disk_plan(BIG, None), ([], 0))

    def test_the_size_of_a_disk_model_counts_its_quantization_alone(self):
        info = {"downloads": 5, "likes": 2, "siblings": self.siblings()}
        with patch.object(hf, "_repo_info", return_value=info):
            stats = hf.fetch_stats(BIG, None, quant="UD-IQ2_XXS")
            whole = hf.fetch_stats(BIG, None)
        self.assertEqual((stats["size_bytes"], stats["downloads"]), (92 * GB, 5))
        self.assertEqual(whole["size_bytes"], 11 * 46 * GB)      # every quantization

    def test_a_quantization_the_repository_lacks_is_an_error(self):
        with patch.object(hf, "_repo_info", return_value={"siblings": self.siblings()}):
            with self.assertRaisesRegex(ValueError, "no GGUF file matching 'Q5'"):
                hf.fetch_stats(BIG, None, quant="Q5")

    def test_a_substring_picks_the_largest_match(self):
        groups = [("c-Q8_0.gguf", 3, ["c"]),                 # largest first, as grouped
                  ("b-Q4_K_M-00001-of-00002.gguf", 2, ["b1", "b2"]),
                  ("a-Q4_K_S.gguf", 1, ["a"])]
        self.assertEqual(hf.gguf_group(groups, "q4_k_m")[0], "b-Q4_K_M-00001-of-00002.gguf")
        self.assertEqual(hf.gguf_group(groups, "Q4")[2], ["b1", "b2"])   # the larger Q4
        self.assertIsNone(hf.gguf_group(groups, "q2"))


class EngineTests(unittest.TestCase):
    cfg = staticmethod(lambda engine: SimpleNamespace(gguf_engine=engine, phollama=""))

    def test_a_disk_model_runs_on_phollama_whatever_its_setting_says(self):
        with patch.dict(models.DISK_MODELS, {MODEL: "UD-IQ2_XXS"}), NO_REASON:
            for engine in ("llama.cpp", "phollama"):
                self.assertEqual(cli._gguf_engine(self.cfg(engine), MODEL, True, False),
                                 "phollama")

    def test_without_phollama_the_boot_stops_and_names_the_model(self):
        reason = ("Phollama v0.13.0 needs macOS 27 or later; this Mac runs 26.1."
                  " A self-built binary works through OLLMLX_PHOLLAMA.")
        with patch.dict(models.DISK_MODELS, {MODEL: "UD-IQ2_XXS"}), \
                patch.object(phollama, "unavailable", return_value=reason):
            with self.assertRaises(SystemExit) as caught:
                cli._gguf_engine(self.cfg("llama.cpp"), MODEL, True, False)
        self.assertEqual(caught.exception.code,
                         f"   {MODEL} runs from disk, which takes Phollama: {reason}")


class PrepareTests(unittest.TestCase):
    """cli._gguf_prepare for a disk model: its own quantization, and a
    cancelled download's leftover shards are completed from the repository."""

    def prepare(self, local, quant):
        home = Path(tempfile.mkdtemp(prefix="mlx-stack-disk-test-"))
        self.addCleanup(os.system, f"rm -rf {home}")
        cfg = SimpleNamespace(hf_hub=home, hf_token=None)
        fetched = []
        remote = [(SHARDS[0], 46 * GB), (SHARDS[1], 46 * GB)]
        with patch.dict(models.DISK_MODELS, {BIG: "UD-IQ2_XXS"}), \
                patch.object(hf, "local_gguf_files", return_value=local), \
                patch.object(hf, "repo_gguf_files", return_value=remote), \
                patch.object(hf, "download",
                             lambda repo, token, hub, allow_patterns: fetched.append(allow_patterns)), \
                patch.object(hf, "gguf_local_path", return_value=Path("/hub/m-00001.gguf")), \
                contextlib.redirect_stdout(io.StringIO()):
            path = cli._gguf_prepare(cfg, BIG, quant)
        return path, fetched

    def test_the_tables_quantization_is_served_when_none_is_named(self):
        local = [(Path(SHARDS[0]).name, 46 * GB), (Path(SHARDS[1]).name, 46 * GB)]
        path, fetched = self.prepare(local, None)
        self.assertEqual((path, fetched), (Path("/hub/m-00001.gguf"), []))

    def test_a_cancelled_download_is_completed_with_the_missing_shards_only(self):
        path, fetched = self.prepare([(Path(SHARDS[0]).name, 46 * GB)], None)
        self.assertEqual(fetched, [SHARDS])
        self.assertEqual(path, Path("/hub/m-00001.gguf"))


class StreamingFlagTests(unittest.TestCase):
    def start(self, disk):
        cfg = SimpleNamespace(mlx_port=19797, api_key="sk-local-llm", kv_bits=0,
                              load_timeout=5, phollama="")
        argv = []
        with patch.object(phollama, "ensure_binary", return_value="/bin/Phollama"), \
                patch.object(phollama, "moe_cache_mib", return_value=16384), \
                patch.object(phollama, "served_model", return_value="name"), \
                patch.object(servers, "attach_phollama"), \
                patch.object(servers, "_start", lambda cmd, *_: argv.extend(cmd) or "proc"), \
                contextlib.redirect_stdout(io.StringIO()):
            proc, served = servers.start_phollama(cfg, "/hub/m.gguf", 8192, disk=disk)
        self.assertEqual((proc, served), ("proc", "name"))
        return argv

    def test_a_disk_model_streams_its_experts_with_a_bounded_cache(self):
        argv = self.start(True)
        self.assertEqual(argv[:2], ["/bin/Phollama", "serve"])
        for flag in ("--cpu-moe", "--lazy-mode", "--batch-size"):
            self.assertIn(flag, argv)
        self.assertEqual(argv[argv.index("--moe-cache-mib") + 1], "16384")
        self.assertEqual(argv[argv.index("--lazy-mode") + 1], "on")
        self.assertEqual(argv[argv.index("--batch-size") + 1], "256")
        self.assertNotIn("--moe-cache-aware", argv)     # routing stays the model's own

    def test_a_model_that_fits_is_loaded_whole(self):
        argv = self.start(False)
        for flag in ("--cpu-moe", "--moe-cache-mib", "--lazy-mode", "--batch-size"):
            self.assertNotIn(flag, argv)

    def test_the_watchdogs_restart_keeps_a_disk_model_streaming(self):
        state = {"backend": "phollama", "gguf_path": "/hub/m.gguf"}
        with patch.object(servers, "start_phollama", return_value=("proc", "name")) as start:
            servers.start_big(SimpleNamespace(api_key="k"), MODEL, state, 8192)
            state["disk"] = True
            servers.start_big(SimpleNamespace(api_key="k"), MODEL, state, 8192)
        self.assertEqual([call.kwargs for call in start.call_args_list],
                         [{"disk": False}, {"disk": True}])


class DownloadTests(TempHub):
    def setUp(self):
        super().setUp()
        self.changed = []
        self.manager = widget.DownloadManager(self.cfg, lambda *args: self.changed.append(args))
        self.plan = (SHARDS, 280 * GB)

    def test_a_disk_model_downloads_only_its_quantization(self):
        spec = self.home / f"download-{BIG.replace('/', '--')}.json"
        idle = patch.object(widget.threading, "Thread", lambda **_kw: SimpleNamespace(start=lambda: None))
        with patch.dict(models.DISK_MODELS, {BIG: "UD-IQ2_XXS"}), \
                patch.object(hf, "disk_plan", return_value=self.plan), \
                patch.object(hf, "is_cached", return_value=False), \
                patch.object(widget.shutil, "disk_usage",
                             lambda _p: SimpleNamespace(free=500 * GB)), \
                patch.object(widget.subprocess, "Popen",
                             return_value=SimpleNamespace(pid=4242, wait=lambda: 0)) as popen, \
                idle:
            status, body = self.manager.start(BIG)
        self.assertEqual((status, body), (202, {"downloading": BIG}))
        argv = popen.call_args_list[0].args[0]
        self.assertEqual(argv[2:5], ["local_llm.download_worker", BIG, str(self.hub)])
        # the set takes hours: an idle Mac stays awake for exactly as long as the worker runs
        self.assertEqual(popen.call_args_list[1].args[0], ["caffeinate", "-i", "-w", "4242"])
        self.assertEqual(json.loads(spec.read_text()), {"allow_patterns": SHARDS})
        self.assertEqual(self.manager.jobs[BIG]["total"], 280 * GB)

    def test_a_model_that_fits_is_fetched_whole_as_before(self):
        idle = patch.object(widget.threading, "Thread", lambda **_kw: SimpleNamespace(start=lambda: None))
        with patch.object(hf, "is_cached", return_value=True), \
                patch.object(hf, "missing_files", return_value=["a"]) as missing, \
                patch.object(widget.subprocess, "Popen",
                             return_value=SimpleNamespace(pid=4242, wait=lambda: 0)) as popen, \
                idle:
            status, _body = self.manager.start(MODEL)
        self.assertEqual(status, 202)
        self.assertEqual(len(popen.call_args_list[0].args[0]), 5)        # no spec file
        missing.assert_called_once_with(self.hub, MODEL, None, patterns=None)

    def test_a_download_the_disk_cannot_hold_is_refused_before_it_starts(self):
        with patch.dict(models.DISK_MODELS, {BIG: "UD-IQ2_XXS"}), \
                patch.object(hf, "disk_plan", return_value=self.plan), \
                patch.object(hf, "is_cached", return_value=False), \
                patch.object(widget.shutil, "disk_usage",
                             lambda _p: SimpleNamespace(free=100 * GB)):
            status, body = self.manager.start(BIG)
        self.assertEqual(status, 507)
        self.assertIn("free disk", body["error"])
        self.assertNotIn(BIG, self.manager.jobs)

    def test_a_quantization_hugging_face_does_not_list_is_refused(self):
        with patch.dict(models.DISK_MODELS, {BIG: "UD-IQ2_XXS"}), \
                patch.object(hf, "disk_plan", return_value=([], 0)), \
                patch.object(hf, "is_cached", return_value=False):
            status, body = self.manager.start(BIG)
        self.assertEqual(status, 502)
        self.assertIn("UD-IQ2_XXS", body["error"])
        self.assertNotIn(BIG, self.manager.jobs)

    def test_completeness_is_judged_on_the_quantizations_shards(self):
        with patch.object(hf, "is_cached", return_value=True), \
                patch.object(hf, "missing_files", return_value=[]) as missing:
            self.assertTrue(self.manager._complete(BIG, SHARDS))
            self.assertFalse(self.manager._complete(BIG, []))     # nothing listed: not whole
        self.assertEqual(missing.call_args_list[0].kwargs["patterns"], SHARDS)


class CatalogTests(TempHub):
    """The catalog lists a disk model by itself: its quantization, whether
    Phollama may serve it here, and — once it is on disk — what it takes in
    memory rather than what it takes on disk."""

    def catalog(self, installed=None, reason=None, ram=128):
        with patch.object(models, "recommend_for_ram", return_value="mlx-community/x"):
            catalog = ModelCatalog(self.cfg)
        catalog.lf = {}
        catalog.ram_gb = ram
        gate = patch.object(phollama, "unavailable", return_value=reason)
        stats = patch.object(hf, "fetch_stats", return_value={
            "downloads": 1_900_000, "likes": 600, "size_bytes": 280 * GB})
        with gate, stats, \
                patch.object(hf, "scan_installed", return_value=installed or []), \
                patch.object(hf, "fetch_page", return_value=[]), \
                patch.object(hf, "model_disk_bytes", return_value=280 * GB), \
                patch.object(hf, "resident_bytes", return_value=24 * GB), \
                patch.object(hf, "measured_speeds", return_value={}), \
                contextlib.redirect_stdout(io.StringIO()):
            return catalog, catalog.list(scope="all", fmt="gguf", **self.query)

    query = {}

    def test_a_disk_model_is_offered_apart_from_the_search_with_one_quantization(self):
        catalog, result = self.catalog()
        disk, = result["disk_models"]
        self.assertEqual(disk["id"], BIG)
        self.assertEqual(disk["disk"], {"quant": "UD-IQ2_XXS", "available": True,
                                        "reason": None, "weights_bytes": 280 * GB})
        self.assertEqual((disk["size_bytes"], disk["runtime"]), (280 * GB, "phollama"))
        self.assertEqual((disk["ram_gb"], disk["fits"]), (None, None))   # unknown until on disk
        self.assertEqual(result["models"], [])                           # not listed twice
        self.assertEqual(result["downloaded"], [])

    def test_the_search_finds_it_by_name(self):
        self.query = {"query": "deepseek-v4.1"}
        _, hit = self.catalog()
        self.query = {"query": "qwen"}
        _, miss = self.catalog()
        self.query = {}
        self.assertEqual([row["id"] for row in hit["disk_models"]], [BIG])
        self.assertEqual(miss["disk_models"], [])

    def test_where_phollama_cannot_run_it_is_offered_with_the_reason(self):
        reason = "Phollama v0.13.0 needs macOS 27 or later; this Mac runs 26.1."
        _catalog, result = self.catalog(reason=reason)
        self.assertEqual(result["disk_models"][0]["disk"],
                         {"quant": "UD-IQ2_XXS", "available": False,
                          "reason": reason, "weights_bytes": 280 * GB})

    def test_on_disk_its_memory_need_is_what_phollama_keeps_not_the_file(self):
        _catalog, result = self.catalog(installed=[(BIG, "279.8 GiB", False)])
        row, = result["downloaded"]
        self.assertEqual((row["ram_gb"], row["fits"]), (24, True))
        self.assertEqual(row["disk"]["weights_bytes"], 280 * GB)
        self.assertEqual(result["disk_models"], [])                    # no longer offered

    def test_on_a_mac_that_cannot_even_hold_that_it_does_not_fit(self):
        _catalog, result = self.catalog(installed=[(BIG, "279.8 GiB", False)], ram=16)
        self.assertEqual(result["downloaded"][0]["fits"], False)


class FormTests(TempHub):
    """The launch form of a disk model: the figures its forecast is drawn
    from, and Phollama offered although the name says no GGUF."""

    def test_the_form_hears_the_quantization_and_where_memory_begins(self):
        with patch.dict(models.DISK_MODELS, {MODEL: "UD-IQ2_XXS"}), \
                patch.object(hf, "model_disk_bytes", return_value=280 * GB), \
                patch.object(hf, "resident_bytes", return_value=24 * GB), CACHE, NO_REASON:
            option = widget._disk_option(self.cfg, MODEL)
        self.assertEqual(option, {"quant": "UD-IQ2_XXS", "weights_bytes": 280 * GB,
                                  "resident_bytes": 24 * GB, "cache_mib": 16384})
        self.assertIsNone(widget._disk_option(self.cfg, "org/other"))

    def test_unloading_a_disk_model_frees_what_it_keeps_not_its_file(self):
        with patch.dict(models.DISK_MODELS, {MODEL: "Q4"}), CACHE, NO_REASON, \
                patch.object(widget, "_main_model", return_value=MODEL), \
                patch.object(hf, "model_disk_bytes", return_value=280 * GB), \
                patch.object(hf, "resident_bytes", return_value=24 * GB):
            self.assertEqual(widget._reclaimable_model_bytes(self.cfg), 24 * GB)

    def test_a_disk_model_without_gguf_in_its_name_is_still_offered_to_phollama(self):
        with patch.dict(models.DISK_MODELS, {"org/plain-name": "Q4"}), NO_REASON:
            option = widget._phollama_option(self.cfg, "org/plain-name")
        self.assertEqual(option["available"], True)


if __name__ == "__main__":
    unittest.main()
