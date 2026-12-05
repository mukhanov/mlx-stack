"""Memory estimates and load decisions for image models, on hardware
profiles from 16 to 128 GB of unified memory."""
import unittest

from local_llm import image_memory
from local_llm.image_memory import GB, Estimate, Machine, decide, estimate, weights_from_files
from local_llm.image_models import EDIT, TXT2IMG, REGISTRY

PROFILES = (16, 24, 32, 48, 64, 96, 128)
OS_AND_APPS = 6 * GB            # what macOS and ordinary apps occupy

# Component sizes as the repositories hold them (Hugging Face, pinned revisions)
KLEIN4 = {"transformer/diffusion_pytorch_model.safetensors": int(7.75e9),
          "text_encoder/model.safetensors": int(8.05e9),
          "vae/diffusion_pytorch_model.safetensors": int(0.17e9),
          "tokenizer/tokenizer.json": 2_000_000}
ZTURBO = {"transformer/diffusion_pytorch_model.safetensors": int(24.62e9),
          "text_encoder/model.safetensors": int(8.05e9),
          "vae/diffusion_pytorch_model.safetensors": int(0.17e9)}
QWEN21 = {"transformer/diffusion_pytorch_model.safetensors": int(14.23e9),
          "text_encoder/model.safetensors": int(17.53e9),
          "vae/diffusion_pytorch_model.safetensors": int(0.68e9)}


def idle(total_gb: int) -> Machine:
    total = total_gb * GB
    return Machine(total_bytes=total, available_bytes=total - OS_AND_APPS,
                   margin_bytes=Machine.margin_for(total))


def with_llm(total_gb: int, weights_gb: float, cache_gb: float, active=False) -> Machine:
    """An 8B text model in 4 bits with its prompt cache, loaded and idle."""
    total = total_gb * GB
    rss = int(weights_gb * GB)
    machine = idle(total_gb)
    return Machine(total_bytes=total, available_bytes=machine.available_bytes - rss,
                   margin_bytes=machine.margin_bytes,
                   llm_reserve_bytes=max(0, int(cache_gb * GB)), llm_reclaimable_bytes=rss,
                   llm_active=active)


def est(model, variant, level, width=1024, height=1023 + 1, files=None, measured=None):
    return estimate(REGISTRY[model], variant, level, width, height, files or {}, 0, measured)


class EstimateTests(unittest.TestCase):
    def test_weights_are_split_by_component(self):
        weights = weights_from_files(KLEIN4)
        self.assertEqual(weights.transformer, int(7.75e9))
        self.assertEqual(weights.text_encoder, int(8.05e9))
        self.assertEqual(weights.vae, int(0.17e9))
        self.assertEqual(weights.other, 2_000_000)
        self.assertEqual(weights.total, sum(KLEIN4.values()))

    def test_load_peak_holds_the_biggest_component_twice(self):
        # MFLUX calls model.update() with a component's weights, then nn.quantize()
        # on top: both copies are resident while that component is quantized
        for level in (8, 6, 4, 3):
            e = est("flux2-klein-4b", TXT2IMG, level, files=KLEIN4)
            expected = (int(8.05e9) * (1 + image_memory.QUANT_RATIO[level])
                        + (int(7.75e9) + int(0.17e9)) * image_memory.QUANT_RATIO[level]
                        + 2_000_000 + image_memory.LOAD_OVERHEAD)
            self.assertEqual(e.load_peak_bytes, int(expected))
        bf16 = est("flux2-klein-4b", TXT2IMG, None, files=KLEIN4)
        self.assertEqual(bf16.load_peak_bytes, sum(KLEIN4.values()) + image_memory.LOAD_OVERHEAD)
        self.assertGreater(est("flux2-klein-4b", TXT2IMG, 4, files=KLEIN4).load_peak_bytes,
                           est("flux2-klein-4b", TXT2IMG, 4, files=KLEIN4).generation_peak_bytes)

    def test_resident_scales_with_the_level(self):
        sizes = [est("flux2-klein-4b", TXT2IMG, level, files=KLEIN4).resident_bytes
                 for level in (None, 8, 6, 4, 3)]
        self.assertEqual(sizes, sorted(sizes, reverse=True))
        self.assertAlmostEqual(sizes[1] / sizes[0], 0.5625, delta=0.01)
        self.assertAlmostEqual(sizes[3] / sizes[0], 0.3125, delta=0.01)

    def test_components_the_runtime_excludes_stay_full_size(self):
        # Qwen-Image-2.1 text to image does not quantize its text encoder
        e = est("qwen-image-2.1", TXT2IMG, 4, files=QWEN21)
        expected = (int(14.23e9) + int(0.68e9)) * 0.3125 + int(17.53e9)
        self.assertAlmostEqual(e.resident_bytes / expected, 1.0, delta=0.001)
        # and its load peak never doubles the encoder it does not quantize
        self.assertLess(e.load_peak_bytes, int(14.23e9) * 1.3125 + int(17.53e9) + int(0.68e9)
                        + image_memory.LOAD_OVERHEAD)
        # its edit variant does quantize it
        e = est("qwen-image-2.1", EDIT, 4, files=QWEN21)
        expected = (int(14.23e9) + int(17.53e9)) * 0.3125 + int(0.68e9)
        self.assertAlmostEqual(e.resident_bytes / expected, 1.0, delta=0.001)

    def test_generation_peak_grows_with_resolution_and_references(self):
        small = est("flux2-klein-4b", TXT2IMG, 4, 512, 512, KLEIN4)
        mid = est("flux2-klein-4b", TXT2IMG, 4, 1024, 1024, KLEIN4)
        large = est("flux2-klein-4b", TXT2IMG, 4, 2048, 2048, KLEIN4)
        self.assertGreater(large.overhead_bytes, small.overhead_bytes * 3)
        # linear in pixels above the fixed part
        self.assertAlmostEqual((large.overhead_bytes - mid.overhead_bytes),
                               4 * (mid.overhead_bytes - small.overhead_bytes), delta=GB * 0.01)
        self.assertEqual(small.resident_bytes, large.resident_bytes)
        refs = estimate(REGISTRY["flux2-klein-4b"], EDIT, 4, 1024, 1024, KLEIN4, 5)
        self.assertGreater(refs.overhead_bytes, est("flux2-klein-4b", EDIT, 4, files=KLEIN4).overhead_bytes)

    def test_flux3_estimate_matches_the_published_measurements(self):
        # MFLUX README, FLUX 3 Image Klein, 1024x1024, 16 steps on an M4 Pro:
        # -q 8 peaks at 22.8 GB, -q 4 at 18.5 GB (text encoder kept resident)
        files = {"transformer/diffusion_pytorch_model.safetensors": int(11.1e9),
                 "text_encoder/model.safetensors": int(8.89e9),
                 "vae/diffusion_pytorch_model.safetensors": int(0.34e9)}
        # the README reports decimal GB; the estimate must sit at or above the
        # measurement, and within 4 GB of it
        for level, published in ((8, 22.8), (6, 20.6), (4, 18.5)):
            e = est("flux3-image-klein", TXT2IMG, level, files=files)
            peak = max(e.load_peak_bytes, e.generation_peak_bytes)
            self.assertGreaterEqual(peak, published * 1e9 - 0.5e9)
            self.assertLess(peak, published * 1e9 + 4e9)

    def test_a_measurement_replaces_the_estimate_for_that_size_and_up(self):
        measured = (int(9.0 * GB), 1024, 1024)
        e = est("flux2-klein-4b", TXT2IMG, 4, files=KLEIN4, measured=measured)
        self.assertFalse(e.estimated)
        self.assertEqual(e.measured_peak_bytes, measured[0])
        self.assertGreaterEqual(e.generation_peak_bytes, e.resident_bytes)
        smaller = est("flux2-klein-4b", TXT2IMG, 4, 512, 512, KLEIN4, measured=measured)
        self.assertFalse(smaller.estimated)          # measured at a larger size
        bigger = est("flux2-klein-4b", TXT2IMG, 4, 2048, 2048, KLEIN4, measured=measured)
        self.assertTrue(bigger.estimated)            # never extrapolate downwards... upwards

    def test_an_already_quantized_checkpoint_loads_at_its_size(self):
        import dataclasses
        saved = dataclasses.replace(REGISTRY["z-image-turbo"], stored_quantize=4)
        files = {"transformer/0.safetensors": int(3.5e9), "text_encoder/0.safetensors": int(2.3e9),
                 "vae/0.safetensors": int(0.16e9)}
        for requested in (None, 4, 8):
            e = estimate(saved, TXT2IMG, requested, 1024, 1024, files)
            self.assertEqual(e.quantize, None)
            self.assertEqual(e.resident_bytes, sum(files.values()))
            self.assertEqual(e.min_ram_bytes, sum(files.values()) + image_memory.LOAD_OVERHEAD // 2
                             + image_memory.OS_BASELINE)


class RatingTests(unittest.TestCase):
    """The rating of an image checkpoint, in the shape of llmfit's."""

    def ratings(self, ram_gb=128, bandwidth=614.0):
        return {m.key: __import__("local_llm.image_models", fromlist=["rate"]).rate(
            m, ram_gb * GB, 20 * GB, None, bandwidth) for m in REGISTRY.values()}

    def test_shape_and_range(self):
        for key, rating in self.ratings().items():
            self.assertLessEqual({"score", "quality", "speed", "fit", "steps", "params",
                                  "mem", "est_seconds", "measured", "use_case"},
                                 set(rating), key)
            for name in ("score", "quality", "speed", "fit"):
                self.assertTrue(0 <= rating[name] <= 100, (key, name, rating[name]))
            self.assertFalse(rating["measured"])          # nothing measured yet

    def test_fast_small_models_outrank_slow_large_ones_on_a_big_mac(self):
        r = self.ratings()
        self.assertEqual(max(r, key=lambda k: r[k]["score"]), "flux2-klein-4b")
        self.assertGreater(r["flux2-klein-4b"]["speed"], r["flux3-image-klein"]["speed"])
        self.assertGreater(r["flux2-klein-9b"]["speed"], r["flux2-klein-base-9b"]["speed"])
        # base checkpoints are the quality reference above their distilled sibling
        self.assertGreater(r["flux2-klein-base-9b"]["quality"], r["flux2-klein-9b"]["quality"])
        self.assertGreater(r["qwen-image"]["quality"], r["z-image-turbo"]["quality"])
        self.assertTrue(r["flux2-klein-4b"]["distilled"])
        self.assertFalse(r["dev"]["distilled"])

    def test_time_estimate_scales_with_steps_parameters_and_the_chip(self):
        def est(key, bandwidth=614.0):
            return __import__("local_llm.image_models", fromlist=["rate"]).rate(
                REGISTRY[key], 128 * GB, 20 * GB, None, bandwidth)["est_seconds"]
        self.assertAlmostEqual(est("flux2-klein-4b"), 4 * 4.0 * 0.45, places=1)
        self.assertAlmostEqual(est("dev"), 25 * 12.0 * 0.45, places=1)
        slower_chip = est("flux2-klein-4b", 273.0)
        self.assertAlmostEqual(slower_chip / est("flux2-klein-4b"), 614.0 / 273.0, places=2)

    def test_a_measurement_replaces_the_chip_estimate(self):
        rate = __import__("local_llm.image_models", fromlist=["rate"]).rate
        model = REGISTRY["flux2-klein-4b"]
        measured = rate(model, 128 * GB, 20 * GB, 1.8, 273.0)     # a slow chip, measured here
        self.assertTrue(measured["measured"])
        self.assertAlmostEqual(measured["est_seconds"], 7.2, places=1)
        self.assertEqual(measured["speed"], 100.0)

    def test_fit_follows_the_memory_the_mac_has(self):
        rate = __import__("local_llm.image_models", fromlist=["rate"]).rate
        model = REGISTRY["z-image-turbo"]
        self.assertEqual(rate(model, 16 * GB, 36 * GB)["fit"], 0.0)       # does not fit
        self.assertLess(rate(model, 48 * GB, 36 * GB)["fit"], rate(model, 128 * GB, 36 * GB)["fit"])
        self.assertEqual(rate(model, 128 * GB, 36 * GB)["use_case"], "Fast")
        self.assertEqual(rate(REGISTRY["seedvr2-3b"], 128 * GB, 12 * GB)["use_case"], "Upscaling")
        self.assertIsNone(rate(REGISTRY["seedvr2-3b"], 128 * GB, 12 * GB)["est_seconds"])


class DecisionTests(unittest.TestCase):
    def test_fits_without_touching_the_text_model(self):
        # an 8B text model in 4 bits with a 2 GB prompt cache, loaded and idle
        for total in PROFILES:
            machine = with_llm(total, weights_gb=5, cache_gb=2)
            e = est("flux2-klein-4b", TXT2IMG, 4, files=KLEIN4)
            d = decide(machine, e)
            self.assertEqual(d.allowed, total >= 32, total)
            self.assertFalse(d.needs_unload)

    def test_the_llm_cache_reserve_can_block_a_load(self):
        # the same machine, but the text model may still grow a 6 GB cache
        machine = with_llm(32, weights_gb=5, cache_gb=6)
        self.assertFalse(decide(machine, est("flux2-klein-4b", TXT2IMG, 4, files=KLEIN4)).allowed)
        self.assertTrue(decide(with_llm(48, weights_gb=5, cache_gb=6),
                               est("flux2-klein-4b", TXT2IMG, 4, files=KLEIN4)).allowed)

    def test_exclusive_policy_unloads_the_text_model_when_that_helps(self):
        machine = with_llm(32, weights_gb=12, cache_gb=2)
        e = est("flux2-klein-4b", TXT2IMG, 4, files=KLEIN4)
        self.assertFalse(decide(machine, e).allowed)           # concurrent: no room
        machine = Machine(**{**machine.__dict__, "policy": "exclusive"})
        d = decide(machine, e)
        self.assertTrue(d.allowed)
        self.assertTrue(d.needs_unload)
        self.assertLessEqual(max(e.load_peak_bytes, e.generation_peak_bytes), d.free_bytes)

    def test_never_unloads_during_a_text_request(self):
        machine = with_llm(32, weights_gb=12, cache_gb=2, active=True)
        machine = Machine(**{**machine.__dict__, "policy": "exclusive"})
        d = decide(machine, est("flux2-klein-4b", TXT2IMG, 4, files=KLEIN4))
        self.assertFalse(d.allowed)
        self.assertFalse(d.needs_unload)
        self.assertIn("answering a request", d.reason)

    def test_manual_policy_requires_force(self):
        machine = with_llm(16, weights_gb=5, cache_gb=1)
        machine = Machine(**{**machine.__dict__, "policy": "manual"})
        e = est("flux2-klein-4b", TXT2IMG, 4, files=KLEIN4)
        d = decide(machine, e)
        self.assertFalse(d.allowed)
        self.assertTrue(d.force_required)
        self.assertIn("manual confirmation", d.reason)
        self.assertTrue(decide(machine, e, force=True).allowed)
        self.assertTrue(decide(machine, e, force=True).warn)

    def test_a_refusal_explains_the_shortfall(self):
        machine = idle(16)
        d = decide(machine, est("z-image-turbo", TXT2IMG, 4, files=ZTURBO))
        self.assertFalse(d.allowed)
        self.assertGreater(d.shortfall_bytes, 0)
        self.assertIn("GB", d.reason)

    def test_already_loaded_needs_only_the_overhead(self):
        machine = idle(32)
        e = est("z-image-turbo", TXT2IMG, 4, files=ZTURBO)
        self.assertFalse(decide(machine, e).allowed)          # the load peak is the blocker
        self.assertTrue(decide(machine, e, already_loaded=True).allowed)
        self.assertGreater(e.overhead_bytes, 3 * GB)          # 4 GB at 1024x1024
        tight = Machine(total_bytes=32 * GB, available_bytes=int(4.5 * GB), margin_bytes=0)
        self.assertTrue(decide(tight, e, already_loaded=True).allowed)
        tight = Machine(total_bytes=32 * GB, available_bytes=int(3.5 * GB), margin_bytes=0)
        self.assertFalse(decide(tight, e, already_loaded=True).allowed)

    def test_low_memory_warns_but_allows(self):
        total = 32
        machine = with_llm(total, weights_gb=0, cache_gb=0)
        machine = Machine(**{**machine.__dict__,
                             "available_bytes": machine.available_bytes - int(6 * GB)})
        d = decide(machine, est("flux2-klein-4b", TXT2IMG, 4, files=KLEIN4))
        self.assertTrue(d.allowed)
        self.assertTrue(d.warn)

    def test_margin_default_scales_with_ram(self):
        self.assertEqual(Machine.margin_for(16 * GB), 4 * GB)
        self.assertEqual(Machine.margin_for(128 * GB), int(12.8 * GB))
        self.assertEqual(Machine.margin_for(128 * GB, 1024), 1024)

    def test_unknown_policy_is_refused(self):
        with self.assertRaises(ValueError):
            decide(Machine(total_bytes=1, available_bytes=1, policy="greedy"), est(
                "flux2-klein-4b", TXT2IMG, 4, files=KLEIN4))


class HardwareProfileTests(unittest.TestCase):
    """What each profile can do with the official checkpoints, idle machine."""

    def able(self, total_gb, model, level, files):
        return decide(idle(total_gb), est(model, TXT2IMG, level, files=files)).allowed

    def test_flux2_klein_4b_is_the_entry_point_from_24_gb(self):
        # 4-bit: the text encoder (8 GB) materializes twice while the rest
        # sits at 4 bits → about 13 GiB; measured through the worker: 10.2 GiB
        for total in PROFILES:
            self.assertEqual(self.able(total, "flux2-klein-4b", 4, KLEIN4), total >= 24, total)
            self.assertEqual(self.able(total, "flux2-klein-4b", 8, KLEIN4), total >= 32, total)
            self.assertEqual(self.able(total, "flux2-klein-4b", None, KLEIN4), total >= 32, total)

    def test_z_image_turbo_needs_48_gb_because_of_its_load_peak(self):
        for total in PROFILES:
            self.assertEqual(self.able(total, "z-image-turbo", 4, ZTURBO), total >= 48, total)

    def test_qwen_image_2_1_turbo_needs_48_gb_with_its_text_encoder(self):
        # its 17.5 GB text encoder is never quantized: it sets the load peak
        for total in PROFILES:
            self.assertEqual(self.able(total, "qwen-image-2.1-turbo", 4, QWEN21), total >= 48,
                             total)

    def test_higher_resolution_needs_more_than_the_minimum(self):
        self.assertTrue(self.able(48, "z-image-turbo", 4, ZTURBO))
        self.assertTrue(decide(idle(48), est("z-image-turbo", TXT2IMG, 4, 1536, 1536, ZTURBO)).allowed)
        self.assertTrue(decide(idle(48), est("z-image-turbo", TXT2IMG, 4, 2048, 2048, ZTURBO)).allowed)
        self.assertTrue(decide(idle(32), est("flux2-klein-4b", TXT2IMG, 4, 2048, 2048, KLEIN4)).allowed)

    def test_no_official_checkpoint_loads_on_16_gb_on_the_fly(self):
        big = int(6.6e9)      # a 20 GB checkpoint, smaller than any official one
        for model in REGISTRY.values():
            for variant in model.variants:
                files = {"transformer/x.safetensors": big, "vae/x.safetensors": big,
                         "text_encoder/x.safetensors": big}
                e = estimate(model, variant, 4, 1024, 1024, files)
                self.assertGreater(e.min_ram_bytes, 16 * GB, model.key)


if __name__ == "__main__":
    unittest.main()
