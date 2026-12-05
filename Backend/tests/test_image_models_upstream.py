"""The image catalog against the installed MFLUX runtime.

Skipped unless the runtime is installed (~/.mlx-stack/runtimes/mflux). Every
fact the catalog states about a checkpoint — its repository, the pinned
revision, the MFLUX aliases, the files the runtime reads, and the parameters
each variant's generate_image accepts — is compared with the library itself,
so a bump of the pinned mflux version that changes any of it fails here
instead of at load time.
"""
import json
import os
import subprocess
import unittest
from pathlib import Path

from local_llm import image_models
from local_llm.mflux_runtime import PINNED_VERSION

VENV = Path("~/.mlx-stack/runtimes/mflux/venv").expanduser()
PYTHON = VENV / "bin" / "python"
WORKER = Path(image_models.__file__).with_name("mflux_worker.py")
R = image_models.REGISTRY

# (family, variant) -> the catalog checkpoint that loads it, the worker's
# variant class, and the weight definition whose download patterns the
# runtime uses for it
VARIANTS = {
    ("z-image", "txt2img"): (R["z-image-turbo"],
                             "mflux.models.z_image.variants.z_image:ZImage",
                             "mflux.models.z_image.weights.z_image_weight_definition:ZImageWeightDefinition"),
    ("flux1", "txt2img"): (R["dev"], "mflux.models.flux.variants.txt2img.flux:Flux1",
                           "mflux.models.flux.weights.flux_weight_definition:FluxWeightDefinition"),
    ("flux1", "edit"): (R["dev-kontext"],
                        "mflux.models.flux.variants.kontext.flux_kontext:Flux1Kontext",
                        "mflux.models.flux.weights.flux_weight_definition:FluxWeightDefinition"),
    ("flux1", "fill"): (R["dev-fill"], "mflux.models.flux.variants.fill.flux_fill:Flux1Fill",
                        "mflux.models.flux.weights.flux_weight_definition:FluxWeightDefinition"),
    ("flux2", "txt2img"): (R["flux2-klein-4b"],
                           "mflux.models.flux2.variants.txt2img.flux2_klein:Flux2Klein",
                           "mflux.models.flux2.weights.flux2_weight_definition:Flux2KleinWeightDefinition"),
    ("flux2", "edit"): (R["flux2-klein-4b"],
                        "mflux.models.flux2.variants.edit.flux2_klein_edit:Flux2KleinEdit",
                        "mflux.models.flux2.weights.flux2_weight_definition:Flux2KleinWeightDefinition"),
    ("flux3", "txt2img"): (R["flux3-image-klein"],
                           "mflux.models.flux3.variants.txt2img.flux3_klein:Flux3Klein",
                           "mflux.models.flux3.weights.flux3_weight_definition:Flux3KleinWeightDefinition"),
    ("flux3", "edit"): (R["flux3-image-klein"],
                        "mflux.models.flux3.variants.edit.flux3_klein_edit:Flux3KleinEdit",
                        "mflux.models.flux3.weights.flux3_weight_definition:Flux3KleinWeightDefinition"),
    ("qwen-image", "txt2img"): (R["qwen-image"],
                                "mflux.models.qwen.variants.txt2img.qwen_image:QwenImage",
                                "mflux.models.qwen.weights.qwen_weight_definition:QwenWeightDefinition"),
    ("qwen-image", "edit"): (R["qwen-image-edit"],
                             "mflux.models.qwen.variants.edit.qwen_image_edit:QwenImageEdit",
                             "mflux.models.qwen.weights.qwen_weight_definition:QwenWeightDefinition"),
    # Qwen-Image-2.1 loads from different definitions per variant (the edit
    # variant also reads model_index.json and the scheduler config)
    ("qwen-image-2.1", "txt2img"): (R["qwen-image-2.1"],
                                    "mflux.models.qwen21.variants.txt2img.qwen_image_21:QwenImage21",
                                    ["mflux.models.qwen21.weights.qwen21_weight_definition:Qwen21WeightDefinition",
                                     "mflux.models.qwen21.weights.qwen_image21_weight_definition:QwenImage21WeightDefinition"]),
    ("qwen-image-2.1", "edit"): (R["qwen-image-2.1"],
                                 "mflux.models.qwen21.variants.edit.qwen_image_21_edit:QwenImage21Edit",
                                 "mflux.models.qwen21.weights.qwen_image21_weight_definition:QwenImage21WeightDefinition"),
    ("krea2", "txt2img"): (R["krea-2"], "mflux.models.krea2.variants.txt2img.krea2:Krea2",
                           "mflux.models.krea2.weights.krea2_weight_definition:Krea2WeightDefinition"),
    ("seedvr2", "upscale"): (R["seedvr2-3b"],
                             "mflux.models.seedvr2.variants.upscale.seedvr2:SeedVR2",
                             "mflux.models.seedvr2.weights.seedvr2_weight_definition:SeedVR2WeightDefinition"),
}

# checkpoints whose CLIs ignore --negative-prompt (mflux-capabilities)
NEGATIVE_IGNORED = {"dev", "krea-dev", "z-image-turbo", "qwen-image-2.1-turbo"}

PROBE = r'''
import importlib, inspect, json, sys
from mflux.models.common.config.model_config import AVAILABLE_MODELS, ModelConfig
from mflux.models.common.resolution.model_revisions import ModelRevisions
out = {"registry": {}, "variants": {}, "patterns": {}}
for key, cfg in AVAILABLE_MODELS.items():
    out["registry"][key] = {"repo": cfg.model_name, "aliases": sorted(cfg.aliases),
                            "revision": ModelRevisions.get(cfg.model_name),
                            "supports_guidance": cfg.supports_guidance}
def load(spec):
    module, name = spec.split(":")
    return getattr(importlib.import_module(module), name)
for name, (variant_spec, definition_spec) in json.loads(sys.argv[1]).items():
    patterns = set()
    for spec in definition_spec:
        definition = load(spec)
        try:
            patterns.update(definition.get_download_patterns())
        except TypeError:                      # Krea 2: per checkpoint
            patterns.update(definition.get_download_patterns("krea/Krea-2-Turbo"))
        for tokenizer in definition.get_tokenizers():
            patterns.update(tokenizer.download_patterns or [tokenizer.hf_subdir + "/*"])
    out["patterns"][name] = sorted(patterns)
    klass = load(variant_spec)
    out["variants"][name] = {"init": sorted(k for k in inspect.signature(klass.__init__).parameters if k != "self"),
                             "generate": sorted(inspect.signature(klass.generate_image).parameters)}
print(json.dumps(out))
'''


def installed() -> bool:
    return PYTHON.exists() and os.access(PYTHON, os.X_OK)


@unittest.skipUnless(installed(), "the MFLUX runtime is not installed")
class UpstreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        request = {}
        for (family, variant), (_m, variant_spec, definition_spec) in VARIANTS.items():
            definitions = definition_spec if isinstance(definition_spec, list) else [definition_spec]
            request[f"{family}/{variant}"] = [variant_spec, definitions]
        probe = subprocess.run([str(PYTHON), "-c", PROBE, json.dumps(request)],
                               capture_output=True, text=True, timeout=600, check=True)
        cls.live = json.loads(probe.stdout.strip().splitlines()[-1])
        families = {}
        for family, variant in VARIANTS:
            families.setdefault(family, []).append(variant)
        described = subprocess.run(
            [str(PYTHON), str(WORKER)], env={**os.environ, "HF_HUB_OFFLINE": "1"},
            input=json.dumps({"id": 1, "op": "describe", "args": {"families": families}}) + "\n",
            capture_output=True, text=True, timeout=600, check=True)
        cls.described = json.loads(described.stdout.strip().splitlines()[-1])
        assert cls.described.get("ok"), described.stdout[-500:]

    def test_runtime_version_is_the_pinned_one(self):
        self.assertEqual(self.described["versions"]["mflux"], PINNED_VERSION)

    def test_every_catalog_checkpoint_is_a_registry_entry(self):
        for model in image_models.UPSTREAM:
            with self.subTest(model=model.key):
                live = self.live["registry"][model.key]
                self.assertEqual(live["repo"], model.repos[0].repo)
                self.assertEqual(live["revision"], model.repos[0].revision)
                for alias in image_models.ALIASES[model.key]:
                    self.assertIn(alias, live["aliases"])
                self.assertIn(model.key, self.live["registry"])

    def test_catalog_covers_every_variant_it_claims(self):
        for (family, variant), (model, _spec, _definition) in VARIANTS.items():
            with self.subTest(family=family, variant=variant):
                self.assertEqual(model.family, family)
                self.assertIn(variant, model.variants)

    def test_download_patterns_match_what_the_runtime_reads(self):
        for (family, variant), (model, _spec, _definition) in VARIANTS.items():
            with self.subTest(family=family, variant=variant):
                runtime = set(self.live["patterns"][f"{family}/{variant}"])
                ours = set(model.repos[0].patterns)
                self.assertEqual(ours - runtime, set(),
                                 "the catalog lists files the runtime never reads")
                self.assertTrue(runtime <= ours, f"missing: {sorted(runtime - ours)}")

    # checkpoints MFLUX's CLIs refuse guidance for ("--guidance is only
    # supported for FLUX.2 base models", Z-Image Turbo "forced to 0.0", …):
    # the library's supports_guidance flag only says the architecture has a
    # CFG branch, not that the distilled weights may use it
    GUIDANCE_DISTILLED = {"flux2-klein-4b", "flux2-klein-9b", "z-image-turbo",
                          "qwen-image-2.1-turbo", "schnell", "flux3-image-klein"}

    def test_variant_classes_take_what_the_worker_passes(self):
        for (family, variant), (model, spec, _definition) in VARIANTS.items():
            name = f"{family}/{variant}"
            with self.subTest(variant=name):
                live = self.described["variants"][name]
                self.assertEqual(live["class"], spec, live.get("error"))
                self.assertLessEqual({"model_path", "model_config", "quantize"}, set(live["init"]))
                self.assertLessEqual({"seed"}, set(live["generate"]))
                if variant != "upscale":            # SeedVR2 takes no prompt
                    self.assertIn("prompt", live["generate"])
                # the catalog's capability flags follow these signatures
                self.assertEqual("lora_paths" in live["init"], model.lora)
                self.assertEqual("compute_precision" in live["init"], model.fp16)
                # FLUX.1 has no negative branch and the turbo checkpoints
                # never encode one, although their signatures accept it
                negative = ("negative_prompt" in live["generate"]
                            and model.key not in NEGATIVE_IGNORED)
                self.assertEqual(negative, model.negative)
                if variant == "txt2img":
                    self.assertEqual({"image_path", "image_strength"} <= set(live["generate"]),
                                     model.img2img)
                if variant == "edit":
                    self.assertEqual("image_paths" in live["generate"], model.references > 1)
                    self.assertEqual("mask_image" in live["generate"], model.mask)
                # guidance: offered only where the signature has it and the
                # checkpoint is not one of the guidance-distilled ones
                if "guidance" not in live["generate"]:
                    self.assertIsNone(model.guidance, name)
                elif model.guidance is None:
                    self.assertIn(model.key, self.GUIDANCE_DISTILLED, name)


if __name__ == "__main__":
    unittest.main()
