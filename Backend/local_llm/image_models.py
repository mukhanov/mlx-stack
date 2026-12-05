"""Image model registry: which MFLUX checkpoints MLX Stack offers and what
each of them can do.

Every fact here was read from mflux 0.24.0 (see docs/design/mflux-integration.md):
`repo`/`revision` are the registry entry and the commit `ModelRevisions.PINNED`
names, `patterns` the files its weight and tokenizer definitions download,
`steps` the count in `MODEL_INFERENCE_STEPS`, and the capability flags follow
the `generate_image` signatures and the honoured/ignored/rejected option
contract of the matching CLI (`mflux-capabilities`). A checkpoint is never
described by its repository name: two repositories with "flux" in them can
load into different variant classes. tests/test_image_models_upstream.py
compares this table with the installed runtime.

Users can register checkpoints of their own (community fine-tunes, mflux-save
outputs, local directories) with `add_custom`; they take the capabilities of
the MFLUX base model they name.
"""
import json
import math
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path

from . import runtimes
from .config import write_json

TXT2IMG, EDIT, FILL, CONTROLNET, UPSCALE = ("txt2img", "edit", "fill",
                                            "controlnet", "upscale")

QUANTIZE_LEVELS = (3, 4, 5, 6, 8)
# mlx.nn.quantize groups 64 values with an fp32 scale and zero: bytes per
# value relative to the bf16 on disk
QUANT_RATIO = {None: 1.0, 3: 0.25, 4: 0.3125, 5: 0.375, 6: 0.4375, 8: 0.5625}
# levels offered in Basic mode; the rest sit in Advanced
BASIC_QUANTIZE = (None, 8, 4)

# components each family quantizes on the fly, per variant ("*" = every
# variant): everything not named stays at its stored precision
_QUANTIZABLE = {
    "flux1": {"*": ("transformer", "text_encoder", "vae")},
    "flux2": {"*": ("transformer", "text_encoder", "vae")},
    "flux3": {"*": ("transformer", "text_encoder", "vae")},
    "z-image": {"*": ("transformer", "text_encoder", "vae")},
    "qwen-image": {"*": ("transformer", "vae")},
    "qwen-image-2.1": {TXT2IMG: ("transformer", "vae"),
                       EDIT: ("transformer", "text_encoder"),
                       CONTROLNET: ("transformer", "text_encoder")},
    "krea2": {"*": ("transformer", "vae")},
    "seedvr2": {"*": ("transformer", "vae")},
}

_FLUX1 = ("text_encoder/*.json", "text_encoder/*.safetensors",
          "text_encoder_2/*.json", "text_encoder_2/*.safetensors",
          "tokenizer/**", "tokenizer_2/**", "transformer/*.json",
          "transformer/*.safetensors", "vae/*.json", "vae/*.safetensors")
_FLUX2 = ("added_tokens.json", "chat_template.jinja", "text_encoder/*.json",
          "text_encoder/*.safetensors", "tokenizer/**", "transformer/*.json",
          "transformer/*.safetensors", "vae/*.json", "vae/*.safetensors")
_FLUX3 = ("text_encoder/*.json", "text_encoder/*.safetensors",
          "text_encoder/chat_template.jinja", "text_encoder/chat_template.json",
          "text_encoder/merges.txt", "text_encoder/tokenizer*",
          "text_encoder/vocab.json", "transformer/*.json",
          "transformer/*.safetensors", "vae/*.json", "vae/*.safetensors")
_QWEN = ("added_tokens.json", "chat_template.jinja", "text_encoder/*.json",
         "text_encoder/*.safetensors", "tokenizer/**", "transformer/*.json",
         "transformer/*.safetensors", "vae/*.json", "vae/*.safetensors")
_QWEN21 = ("model_index.json", "processor/**", "scheduler/*.json",
           "text_encoder/*.json", "text_encoder/*.safetensors",
           "transformer/*.json", "transformer/*.safetensors", "vae/*.json",
           "vae/*.safetensors")
_KREA2 = ("added_tokens.json", "chat_template.jinja", "text_encoder/*.json",
          "text_encoder/*.safetensors", "tokenizer/**", "turbo.safetensors",
          "vae/*.json", "vae/*.safetensors")
_APACHE = ("apache-2.0", None, None)
_BFL_DEV = ("other", "FLUX.1-dev Non-Commercial License",
            "https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md")
_BFL_NC = ("other", "FLUX Non-Commercial License",
           "https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/blob/main/LICENSE.md")
_BFL_KOMMUNITY = ("other", "FLUX Kommunity License v1.0",
                  "https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md")


@dataclass(frozen=True)
class Repo:
    """One Hugging Face repository a checkpoint is downloaded from."""
    repo: str
    revision: str | None          # the commit MFLUX pins, None = main
    patterns: tuple               # allow_patterns for the download
    role: str = "weights"         # weights | controlnet


@dataclass(frozen=True)
class ImageModel:
    key: str                      # MFLUX registry key, or the user's id
    name: str
    family: str
    repos: tuple                  # of Repo; [0] is the checkpoint itself
    variants: tuple               # of variant names
    steps: int
    guidance: float | None        # default; None = no CFG branch
    negative: bool
    fp16: bool                    # compute_precision=float16 accepted
    lora: bool
    img2img: bool                 # image_path + image_strength on txt2img
    references: int               # reference images an edit takes (0 = none)
    references_note: str          # where that limit comes from
    mask: bool                    # inpainting with a mask
    params_b: float | None
    license: tuple                # (spdx, name, url)
    gated: bool
    overhead_gb: tuple            # (base GB, GB per megapixel) at generation
    summary: str
    # custom checkpoints only: where the weights are and what they derive from
    source: str = "upstream"      # upstream | community | local
    path: str | None = None       # local directory
    stored_quantize: int | None = None   # an already-quantized checkpoint
    base_model: str | None = None

    def quantizable(self, variant: str) -> tuple:
        per = _QUANTIZABLE.get(self.family, {})
        return per.get(variant) or per.get("*") or ()


# Where a reference-image limit comes from: stated by the MFLUX runtime
# (MAX_REFERENCES), by the model card, or — where neither names a number —
# a cap MLX Stack applies so one request cannot encode an unbounded list.
RUNTIME_LIMIT = "limit stated by the MFLUX runtime"
CARD_LIMIT = "limit from the model card"
APP_CAP = "no limit in mflux; capped by MLX Stack"


def _model(key, name, family, repo, revision, patterns, **kw):
    lic = kw.pop("license", _APACHE)
    overhead = kw.pop("overhead_gb", (2.0, 4.0))
    refs = kw.get("references", 0)
    kw.setdefault("gated", False)
    kw.setdefault("references_note",
                  RUNTIME_LIMIT if refs else "")
    return ImageModel(
        key=key, name=name, family=family,
        repos=(Repo(repo, revision, tuple(patterns)),), license=lic,
        overhead_gb=overhead, **kw)


# The catalog, in display order. `references` is the limit the runtime or the
# model card states; `gated` means Hugging Face asks for the licence to be
# accepted (and a token) before the first download.
UPSTREAM = (
    _model("z-image-turbo", "Z-Image Turbo", "z-image", "Tongyi-MAI/Z-Image-Turbo",
           "f332072aa78be7aecdf3ee76d5c247082da564a6",
           ("text_encoder/*.json", "text_encoder/*.safetensors", "tokenizer/*",
            "transformer/*.json", "transformer/*.safetensors", "vae/*.json",
            "vae/*.safetensors"),
           variants=(TXT2IMG,), steps=9, guidance=None, negative=False, fp16=True,
           lora=True, img2img=True, references=0, mask=False, params_b=6.0,
           overhead_gb=(1.5, 2.5),
           summary="6B, nine steps, Apache-2.0. The fastest good checkpoint; "
                   "needs a 48 GB Mac to quantize on the fly."),
    _model("z-image", "Z-Image", "z-image", "Tongyi-MAI/Z-Image",
           "04cc4abb7c5069926f75c9bfde9ef43d49423021",
           ("text_encoder/*.json", "text_encoder/*.safetensors", "tokenizer/*",
            "transformer/*.json", "transformer/*.safetensors", "vae/*.json",
            "vae/*.safetensors"),
           variants=(TXT2IMG,), steps=50, guidance=4.0, negative=True, fp16=True,
           lora=True, img2img=True, references=0, mask=False, params_b=6.0,
           overhead_gb=(1.5, 2.5),
           summary="6B base checkpoint with guidance and negative prompts."),
    _model("flux2-klein-4b", "FLUX.2 klein 4B", "flux2",
           "black-forest-labs/FLUX.2-klein-4B",
           "e7b7dc27f91deacad38e78976d1f2b499d76a294", _FLUX2,
           variants=(TXT2IMG, EDIT), steps=4, guidance=None, negative=False,
           fp16=True, lora=True, img2img=True, references=10, mask=False,
           references_note=APP_CAP, params_b=4.0, overhead_gb=(1.0, 1.0),
           summary="4B distilled, four steps, Apache-2.0. Text to image and "
                   "edits with up to ten reference images."),
    _model("flux2-klein-9b", "FLUX.2 klein 9B", "flux2",
           "black-forest-labs/FLUX.2-klein-9B",
           "92196c8e11f7b6cf2b7493e037d8c5345c559216", _FLUX2,
           variants=(TXT2IMG, EDIT), steps=4, guidance=None, negative=False,
           fp16=True, lora=True, img2img=True, references=10, mask=False,
           references_note=APP_CAP, params_b=9.0, license=_BFL_NC, gated=True,
           overhead_gb=(1.5, 2.5), summary="9B distilled, four steps. Non-commercial licence."),
    _model("flux2-klein-base-4b", "FLUX.2 klein base 4B", "flux2",
           "black-forest-labs/FLUX.2-klein-base-4B",
           "a3b4f4849157f664bdbc776fd7453c2783562f4d", _FLUX2,
           variants=(TXT2IMG, EDIT), steps=50, guidance=1.0, negative=False,
           fp16=True, lora=True, img2img=True, references=10, mask=False,
           references_note=APP_CAP, params_b=4.0, overhead_gb=(1.0, 1.0),
           summary="4B undistilled: 50 steps with guidance above 1.0."),
    _model("flux2-klein-base-9b", "FLUX.2 klein base 9B", "flux2",
           "black-forest-labs/FLUX.2-klein-base-9B",
           "32773329fbe7e81a90ef971740e8ba4b0364ecf3", _FLUX2,
           variants=(TXT2IMG, EDIT), steps=50, guidance=1.0, negative=False,
           fp16=True, lora=True, img2img=True, references=10, mask=False,
           references_note=APP_CAP, params_b=9.0, license=_BFL_NC, gated=True,
           overhead_gb=(1.5, 2.5), summary="9B undistilled: 50 steps with guidance. Non-commercial licence."),
    _model("flux3-image-klein", "FLUX 3 Image Klein", "flux3",
           "black-forest-labs/flux-3-image-klein",
           "8454017f9ebaada30c998fccd9f67a80c7580f68", _FLUX3,
           variants=(TXT2IMG, EDIT), steps=16, guidance=None, negative=False,
           fp16=True, lora=True, img2img=False, references=10, mask=False,
           params_b=5.6, license=_BFL_KOMMUNITY, gated=True,
           overhead_gb=(1.5, 2.8),
           summary="5.6B distilled, 16 steps, up to ten references, strong text "
                   "rendering. FLUX Kommunity Licence."),
    _model("flux3-image-klein-base", "FLUX 3 Image Klein Base", "flux3",
           "black-forest-labs/flux-3-image-klein-base",
           "1469d27cfb9bb1bd81d3a93f5a023b39dbf136e4", _FLUX3,
           variants=(TXT2IMG, EDIT), steps=50, guidance=3.5, negative=False,
           fp16=True, lora=True, img2img=False, references=10, mask=False,
           params_b=5.6, license=_BFL_KOMMUNITY, gated=True,
           overhead_gb=(1.5, 2.8),
           summary="Undistilled FLUX 3: 50 steps with guidance. FLUX Kommunity Licence."),
    _model("qwen-image-2.1-turbo", "Qwen-Image 2.1 Turbo", "qwen-image-2.1",
           "Qwen/Qwen-Image-2.1-Turbo",
           "fc13ba1986fcb905854dc8de2f52eee395f49b5b", _QWEN21,
           variants=(TXT2IMG, EDIT), steps=8, guidance=None, negative=False,
           fp16=True, lora=True, img2img=True, references=10, mask=True,
           params_b=7.1, overhead_gb=(1.0, 2.0),
           license=("other", "Qwen Research License",
                    "https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE"),
           summary="7B distilled, eight steps; edits with up to ten references "
                   "and masks. Qwen Research Licence."),
    _model("qwen-image-2.1", "Qwen-Image 2.1", "qwen-image-2.1", "Qwen/Qwen-Image-2.1",
           "d26bb61231c349cf6b7896fa83353113880e1ba3", _QWEN21,
           variants=(TXT2IMG, EDIT), steps=40, guidance=1.0, negative=True,
           fp16=True, lora=True, img2img=True, references=10, mask=True,
           params_b=7.1, overhead_gb=(1.0, 2.0),
           license=("other", "Qwen Research License",
                    "https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE"),
           summary="7B base: 40 steps, guidance and negative prompts, edits "
                   "with up to ten references and masks. Qwen Research Licence."),
    _model("krea-2", "Krea 2 Turbo", "krea2", "krea/Krea-2-Turbo",
           "98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7", _KREA2,
           variants=(TXT2IMG,), steps=8, guidance=1.0, negative=True, fp16=False,
           lora=True, img2img=True, references=0, mask=False, params_b=12.0,
           gated=True, overhead_gb=(2.0, 4.0),
           license=("other", "Krea 2 Community License",
                    "https://huggingface.co/krea/Krea-2-Turbo"),
           summary="12B distilled, eight steps, wide style range. Krea 2 "
                   "Community Licence."),
    _model("qwen-image-edit", "Qwen-Image Edit 2509", "qwen-image",
           "Qwen/Qwen-Image-Edit-2509",
           "d3968ef930e841f4c73640fb8afa3b306a78167e", _QWEN,
           variants=(EDIT,), steps=20, guidance=2.5, negative=True, fp16=False,
           lora=True, img2img=False, references=3, mask=False, params_b=20.0,
           references_note=CARD_LIMIT, summary="20B instruction-based editing with up to three input images. "
                   "Apache-2.0; the full checkpoint is 58 GB."),
    _model("qwen-image-edit-2511", "Qwen-Image Edit 2511", "qwen-image",
           "Qwen/Qwen-Image-Edit-2511",
           "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9", _QWEN,
           variants=(EDIT,), steps=20, guidance=2.5, negative=True, fp16=False,
           lora=True, img2img=False, references=3, mask=False, params_b=20.0,
           references_note=CARD_LIMIT, summary="Newer Qwen-Image Edit (November 2025): sharper edits, reads "
                   "its references at timestep 0. Apache-2.0."),
    _model("qwen-image", "Qwen-Image 2512", "qwen-image", "Qwen/Qwen-Image-2512",
           "25468b98e3276ca6700de15c6628e51b7de54a26", _QWEN,
           variants=(TXT2IMG,), steps=20, guidance=3.5, negative=True, fp16=False,
           lora=True, img2img=True, references=0, mask=False, params_b=20.0,
           summary="20B: strong prompt understanding, slow. Apache-2.0; the "
                   "full checkpoint is 58 GB."),
    _model("schnell", "FLUX.1 schnell", "flux1", "black-forest-labs/FLUX.1-schnell",
           "741f7c3ce8b383c54771c7003378a50191e9efe9", _FLUX1,
           variants=(TXT2IMG,), steps=4, guidance=None, negative=False, fp16=False,
           lora=True, img2img=True, references=0, mask=False, params_b=12.0,
           gated=True,
           license=("apache-2.0", None,
                    "https://huggingface.co/black-forest-labs/FLUX.1-schnell"),
           summary="12B, four steps, Apache-2.0. The 2024 legacy family."),
    _model("dev", "FLUX.1 dev", "flux1", "black-forest-labs/FLUX.1-dev",
           "3de623fc3c33e44ffbe2bad470d0f45bccf2eb21", _FLUX1,
           variants=(TXT2IMG,), steps=25, guidance=3.5, negative=False, fp16=False,
           lora=True, img2img=True, references=0, mask=False, params_b=12.0,
           gated=True, license=_BFL_DEV,
           summary="12B, 25 steps with guidance. FLUX.1-dev Non-Commercial Licence."),
    _model("dev-kontext", "FLUX.1 Kontext dev", "flux1",
           "black-forest-labs/FLUX.1-Kontext-dev",
           "24e9dedc4ef646698dc8eb4e18ae2cec3c9fea0d", _FLUX1,
           variants=(EDIT,), steps=25, guidance=2.5, negative=False, fp16=False,
           lora=True, img2img=False, references=1, mask=False, params_b=12.0,
           gated=True, license=_BFL_DEV,
           summary="Instruction-based editing of one image. FLUX.1-dev "
                   "Non-Commercial Licence."),
    _model("dev-fill", "FLUX.1 Fill dev", "flux1", "black-forest-labs/FLUX.1-Fill-dev",
           "358293da0354175698b67ec8299acf928313a78a", _FLUX1,
           variants=(FILL,), steps=25, guidance=30.0, negative=False, fp16=False,
           lora=True, img2img=False, references=1, mask=True, params_b=12.0,
           gated=True, license=_BFL_DEV,
           summary="Inpainting and outpainting with a mask. FLUX.1-dev "
                   "Non-Commercial Licence."),
    _model("krea-dev", "FLUX.1 Krea dev", "flux1",
           "black-forest-labs/FLUX.1-Krea-dev",
           "8162a9c7b05a641be098422bf2fcf335615c2f28", _FLUX1,
           variants=(TXT2IMG,), steps=25, guidance=3.5, negative=False, fp16=False,
           lora=True, img2img=True, references=0, mask=False, params_b=12.0,
           gated=True, license=_BFL_DEV,
           summary="Aesthetic fine-tune of FLUX.1 dev. FLUX.1-dev Non-Commercial Licence."),
    _model("seedvr2-3b", "SeedVR2 3B", "seedvr2", "numz/SeedVR2_comfyUI",
           "09ced71023636e9bc8cdf9cdecfb2625d1e691e8",
           ("ema_vae_fp16.safetensors", "seedvr2_ema_3b_fp16.safetensors"),
           variants=(UPSCALE,), steps=0, guidance=None, negative=False, fp16=False,
           lora=False, img2img=False, references=1, mask=False, params_b=3.0,
           overhead_gb=(2.0, 3.0),
           summary="Diffusion upscaler (2x to 4x). Apache-2.0."),
    _model("seedvr2-7b", "SeedVR2 7B", "seedvr2", "numz/SeedVR2_comfyUI",
           "09ced71023636e9bc8cdf9cdecfb2625d1e691e8",
           ("ema_vae_fp16.safetensors", "seedvr2_ema_7b_fp16.safetensors"),
           variants=(UPSCALE,), steps=0, guidance=None, negative=False, fp16=False,
           lora=False, img2img=False, references=1, mask=False, params_b=7.0,
           overhead_gb=(3.0, 4.0),
           summary="Larger diffusion upscaler (2x to 4x). Apache-2.0."),
)

REGISTRY = {m.key: m for m in UPSTREAM}

# MFLUX's own spellings of the registry keys (aliases from AVAILABLE_MODELS)
ALIASES = {
    "z-image-turbo": ("z-image-turbo", "zimage-turbo"),
    "z-image": ("z-image", "zimage"),
    "flux2-klein-4b": ("flux2-klein-4b", "flux2-klein-4B", "flux2-klein",
                       "klein-4b", "klein-4B"),
    "flux2-klein-9b": ("flux2-klein-9b", "flux2-klein-9B", "klein-9b", "klein-9B"),
    "flux2-klein-base-4b": ("flux2-klein-base-4b", "flux2-klein-base-4B",
                            "flux2-base-4b", "klein-base-4b"),
    "flux2-klein-base-9b": ("flux2-klein-base-9b", "flux2-klein-base-9B",
                            "flux2-base-9b", "klein-base-9b"),
    "flux3-image-klein": ("flux3-image-klein", "flux3-klein", "flux3"),
    "flux3-image-klein-base": ("flux3-image-klein-base", "flux3-klein-base",
                               "flux3-base"),
    "qwen-image-2.1-turbo": ("qwen-image-2.1-turbo", "qwen-2.1-turbo",
                             "qwen-image-turbo-21"),
    "qwen-image-2.1": ("qwen-image-2.1", "qwen-2.1", "qwen-image-21"),
    "krea-2": ("krea-2", "krea2"),
    "qwen-image-edit": ("qwen-image-edit", "qwen-edit", "qwen-edit-plus",
                        "qwen-edit-2509"),
    "qwen-image-edit-2511": ("qwen-image-edit-2511", "qwen-edit-2511"),
    "qwen-image": ("qwen-image", "qwen", "qwen-image-2512", "qwen-2512"),
    "schnell": ("schnell",),
    "dev": ("dev",),
    "dev-kontext": ("dev-kontext",),
    "dev-fill": ("dev-fill",),
    "krea-dev": ("krea-dev", "dev-krea"),
    "seedvr2-3b": ("seedvr2-3b", "seedvr2"),
    "seedvr2-7b": ("seedvr2-7b", "seedvr2-7B"),
}

_ID = re.compile(r"^[a-z0-9][a-z0-9-]{1,63}$")
_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")


# --- capabilities ---------------------------------------------------------------------


def capabilities(model: ImageModel, variant: str | None = None) -> list[str]:
    """Capabilities of a checkpoint (or of one of its variants) that the
    MFLUX runtime can serve, in display order."""
    claimed = set()
    for v in ((variant,) if variant else model.variants):
        if v == TXT2IMG:
            claimed.add(runtimes.IMAGE_GENERATION)
        if v in (EDIT, FILL):
            claimed.add(runtimes.IMAGE_EDITING)
        if v == EDIT and model.references > 1:
            claimed.add(runtimes.MULTI_IMAGE_EDITING)
        if v == FILL or (v == EDIT and model.mask):
            claimed.add(runtimes.INPAINTING)
        if v == CONTROLNET:
            claimed.add(runtimes.CONTROLNET)
        if v == UPSCALE:
            claimed.add(runtimes.UPSCALING)
    if model.img2img and (variant is None or variant == TXT2IMG):
        claimed.add(runtimes.IMAGE_EDITING)
    if model.lora:
        claimed.add(runtimes.LORA)
    return runtimes.capabilities("mflux", claimed)


# --- lookup ---------------------------------------------------------------------------


def resolve(name: str, custom=()) -> ImageModel | None:
    """The catalog entry a request's `model` names: a registry key, an MFLUX
    alias, a Hugging Face repository id, or a registered custom checkpoint."""
    if not isinstance(name, str) or not name.strip():
        return None
    name = name.strip()
    for m in custom:
        if name in (m.key, m.repos[0].repo if m.repos else None, m.path):
            return m
    if name in REGISTRY:
        return REGISTRY[name]
    for key, aliases in ALIASES.items():
        if name in aliases:
            return REGISTRY[key]
    for m in UPSTREAM:
        if name == m.repos[0].repo or name.lower() == m.repos[0].repo.lower():
            return m
    return None


def variant_of(model: ImageModel, kind: str) -> str | None:
    """The variant that serves a request kind on this checkpoint, or None."""
    if kind in model.variants:
        return kind
    if kind == EDIT and model.img2img and TXT2IMG in model.variants:
        return TXT2IMG          # strength-based img2img stands in for an edit
    return None


# --- custom checkpoints ---------------------------------------------------------------


def custom_path(home: Path) -> Path:
    return home / "image-models.json"


def load_custom(home: Path) -> list[ImageModel]:
    try:
        rows = json.loads(custom_path(home).read_text()).get("models", [])
    except (OSError, ValueError, AttributeError):
        return []
    out = []
    for row in rows if isinstance(rows, list) else []:
        base = REGISTRY.get(row.get("base_model")) if isinstance(row, dict) else None
        if base is None or not isinstance(row.get("id"), str):
            continue
        try:
            out.append(_custom(base, row))
        except (TypeError, ValueError, KeyError):
            continue
    return out


def _custom(base: ImageModel, row: dict) -> ImageModel:
    """A registered checkpoint: the base entry with its own weights source.
    A saved, already-quantized checkpoint reports the level it stores, so no
    quantization is applied on the fly and the load peak is its real size."""
    stored = row.get("stored_quantize")
    path = row.get("path") or None
    repo = row.get("repo") or None
    if path:
        repos = ()
    elif repo:
        repos = (Repo(repo, None, ("*",)),)
    else:
        raise ValueError("a custom checkpoint needs a repository or a path")
    return replace(
        base, key=row["id"], name=row.get("name") or row["id"], repos=repos,
        path=path, source="local" if path else "community",
        stored_quantize=int(stored) if stored else None,
        base_model=base.key, summary=row.get("notes") or base.summary,
        license=tuple(row.get("license") or base.license), gated=False)


def add_custom(home: Path, base_model: str, model_id: str, name: str = "",
               repo: str | None = None, path: str | None = None,
               stored_quantize: int | None = None, notes: str = "",
               license: tuple | None = None) -> ImageModel:
    """Register a checkpoint of the user's own. ValueError explains what is
    wrong with the request; nothing is downloaded and nothing is executed."""
    base = resolve(base_model)
    if base is None or base.source != "upstream":
        raise ValueError(f"unknown MFLUX base model: {base_model}")
    model_id = (model_id or "").strip().lower()
    if not _ID.match(model_id) or model_id in REGISTRY:
        raise ValueError("the id must be lowercase letters, digits and dashes,"
                         " and not a catalog name")
    if bool(repo) == bool(path):
        raise ValueError("give either a Hugging Face repository or a local path")
    if repo and not _REPO.match(repo.strip()):
        raise ValueError("expected a repository like org/model")
    if stored_quantize is not None and stored_quantize not in QUANTIZE_LEVELS:
        raise ValueError("stored_quantize must be one of "
                         + ", ".join(map(str, QUANTIZE_LEVELS)))
    if path:
        p = Path(path).expanduser()
        if not p.is_dir():
            raise ValueError(f"{path} is not a directory")
        if not any(p.rglob("*.safetensors")):
            raise ValueError(f"{path} holds no safetensors weights")
        path = str(p.resolve())
    existing = [m for m in load_custom(home) if m.key != model_id]
    model = _custom(base, {"id": model_id, "name": name.strip() or model_id,
                           "repo": repo.strip() if repo else None, "path": path,
                           "stored_quantize": stored_quantize, "notes": notes.strip(),
                           "license": license or base.license})
    write_json(custom_path(home), {"models": [_unmodel(m) for m in [*existing, model]]})
    return model


def remove_custom(home: Path, model_id: str) -> bool:
    models = load_custom(home)
    kept = [m for m in models if m.key != model_id]
    if len(kept) == len(models):
        return False
    write_json(custom_path(home), {"models": [_unmodel(m) for m in kept]})
    return True


def _unmodel(model: ImageModel) -> dict:
    return {"id": model.key, "name": model.name, "base_model": model.base_model,
            "repo": model.repos[0].repo if model.repos else None,
            "path": model.path, "stored_quantize": model.stored_quantize,
            "notes": model.summary if model.summary != REGISTRY[model.base_model].summary
            else "", "license": list(model.license)}


def all_models(home: Path) -> list[ImageModel]:
    return [*UPSTREAM, *load_custom(home)]


# --- rating --------------------------------------------------------------------------

# Seconds per denoise step per billion parameters at 1024×1024, measured
# through the worker on an M5 Max (614 GB/s in llmfit's table): FLUX.2 klein
# 4B at 4-bit takes 1.8 s per step. Other chips scale by that bandwidth table,
# the way llmfit estimates tokens per second. A measured run replaces it.
_REFERENCE_BW = 614.0
_SECONDS_PER_STEP_PER_B = 0.45
_SPEED_TARGET_SECONDS = 10.0      # 100 speed points at this time per image
_DISTILLED_STEPS = 16             # distilled checkpoints run 4–16 steps

# use case -> (weights (quality, speed, fit))
_USE_CASES = {
    "Fast": (0.30, 0.50, 0.20),
    "Quality": (0.55, 0.15, 0.30),
    "Upscaling": (0.50, 0.30, 0.20),
}


def _clamp(value: float) -> float:
    return max(0.0, min(100.0, value))


def rate(model: "ImageModel", ram_bytes: int, need_bytes: int,
         measured_sps: float | None = None, bandwidth: float | None = None):
    """The rating of an image checkpoint on this machine, in the shape of
    llmfit's rating for text models: sub-scores 0–100 (quality, speed, fit),
    a composite score, the RAM it needs (`mem`, GB) and a use case.

    A heuristic, from the checkpoint's own facts: quality ~ √parameters with
    a bonus for undistilled (base) checkpoints, speed from steps ×
    parameters at 1024×1024 (a measured seconds-per-step wins), fit from the
    memory it needs against this Mac's RAM. Upscalers get no time estimate:
    theirs depends on the output size."""
    params = model.params_b or 0.0
    steps = model.steps or 0
    distilled = 0 < steps <= _DISTILLED_STEPS
    upscaler = UPSCALE in model.variants
    quality = 30.0 + 9.0 * math.sqrt(params) + (0.0 if distilled else 12.0)
    if model.stored_quantize:
        quality -= 4.0              # already-quantized checkpoint on disk
    quality = _clamp(quality)

    est_seconds = None
    if upscaler:
        speed = _clamp(150.0 / params) if params else 0.0
    else:
        if measured_sps:
            sps = measured_sps        # measured here, at this machine's speed
        else:
            bw = bandwidth or _REFERENCE_BW
            sps = params * _SECONDS_PER_STEP_PER_B * (_REFERENCE_BW / bw)
        est_seconds = round(steps * sps, 1)
        speed = _clamp(_SPEED_TARGET_SECONDS * 100.0 / max(0.1, est_seconds))

    ram_gb = ram_bytes / 1024 ** 3
    need_gb = need_bytes / 1024 ** 3
    if need_gb > ram_gb:
        fit = 0.0
    else:
        fit = _clamp(100.0 * math.exp(-0.5 * ((need_gb / ram_gb - 0.25) / 0.25) ** 2))
    use_case = "Upscaling" if upscaler else "Fast" if distilled else "Quality"
    w_q, w_s, w_f = _USE_CASES[use_case]
    return {
        "score": round(w_q * quality + w_s * speed + w_f * fit, 1),
        "quality": round(quality, 1), "speed": round(speed, 1), "fit": round(fit, 1),
        "steps": steps, "params": params, "mem": round(need_gb, 1),
        "est_seconds": est_seconds, "measured": bool(measured_sps) and not upscaler,
        "distilled": distilled, "use_case": use_case, "ram_gb": round(ram_gb),
    }


# --- on disk --------------------------------------------------------------------------

_TRANSFORMER = re.compile(r"^(transformer/|turbo\.safetensors$|seedvr2_ema_)")
_TEXT_ENCODER = re.compile(r"^text_encoder")


def component_of(name: str) -> str:
    if _TRANSFORMER.match(name):
        return "transformer"
    if _TEXT_ENCODER.match(name):
        return "text_encoder"
    if name.startswith("vae/"):
        return "vae"
    return "other"


def snapshot_dir(hf_hub: Path, repo: Repo) -> Path | None:
    """The cached snapshot MFLUX will read: the pinned revision's directory
    when one is pinned, else the newest complete-looking snapshot."""
    snaps = hf_hub / ("models--" + repo.repo.replace("/", "--")) / "snapshots"
    if not snaps.is_dir():
        return None
    if repo.revision:
        d = snaps / repo.revision
        return d if d.is_dir() else None
    candidates = [d for d in snaps.iterdir() if d.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda d: d.stat().st_mtime)


def _matches(name: str, patterns) -> bool:
    import fnmatch
    for p in patterns:
        if fnmatch.fnmatch(name, p) or name == p:
            return True
        if p.endswith("/**") and (name == p[:-3] or name.startswith(p[:-2])):
            return True
    return False


def local_files(hf_hub: Path, model: ImageModel) -> dict:
    """{file name: bytes} of the checkpoint's files that are on disk with
    working links, by component. Local directories list everything."""
    out = {}
    if model.path:
        root = Path(model.path)
        for f in root.rglob("*"):
            if f.is_file() and not f.name.startswith("._"):
                out[str(f.relative_to(root))] = f.stat().st_size
        return out
    for repo in model.repos:
        snap = snapshot_dir(hf_hub, repo)
        if snap is None:
            continue
        for f in snap.rglob("*"):
            rel = str(f.relative_to(snap))
            if _matches(rel, repo.patterns) and f.is_file():
                out[rel] = f.stat().st_size
    return out


def is_downloaded(hf_hub: Path, model: ImageModel, sizes: dict | None = None) -> bool:
    """Do the checkpoint's files exist locally? With `sizes` ({name: bytes}
    from the Hub), every file of the pinned revision must be present at its
    full size; without it, the snapshot must hold weights for each component
    the download patterns name."""
    have = local_files(hf_hub, model)
    if not have:
        return False
    if model.path or not sizes:
        names = set(have)
        return any(n.endswith(".safetensors") for n in names) and all(
            any(n == p or n.startswith(p) for n in names)
            for repo in model.repos for p in repo.patterns
            if p.endswith("/")) and (not model.path or True)
    return all(have.get(n) == s for n, s in sizes.items() if s)


def disk_bytes(hf_hub: Path, model: ImageModel) -> int:
    return sum(local_files(hf_hub, model).values())


def repo_bytes(info: dict, patterns) -> tuple[int, dict, int]:
    """(bytes to download, {file: bytes}, bytes of the whole repository) for
    a Hub repository listing restricted to `patterns`."""
    files = {}
    total = 0
    for s in info.get("siblings", []):
        name, size = s.get("rfilename", ""), int(s.get("size") or 0)
        total += size
        if name and _matches(name, patterns):
            files[name] = size
    return sum(files.values()), files, total


def revision_bytes(hf_hub: Path, repo: Repo) -> int:
    """Bytes already on disk for one repository's snapshot."""
    snap = snapshot_dir(hf_hub, repo)
    if snap is None:
        return 0
    return sum(f.stat().st_size for f in snap.rglob("*")
               if f.is_file() and _matches(str(f.relative_to(snap)), repo.patterns))
