"""Inference runtimes and capabilities.

A runtime is an engine (mlx-lm, llama.cpp, MFLUX); a capability is something a
model served by that runtime can do. The two are kept apart on purpose: the
runtime says what is possible in principle, the model catalog says what a
concrete checkpoint can do (image_models.py decides that from the MFLUX variant
classes its weights load into; the text catalog from the repository's pipeline).
A capability is only offered when both agree — `capabilities()`.

Modalities are open-ended so an audio or embedding runtime can join
without touching the queue, the storage or the API: it carries a modality of
its own and declares the capabilities it supports.
"""

TEXT_GENERATION = "text_generation"
VISION_UNDERSTANDING = "vision_understanding"
IMAGE_GENERATION = "image_generation"
IMAGE_EDITING = "image_editing"
MULTI_IMAGE_EDITING = "multi_image_editing"
INPAINTING = "inpainting"
CONTROLNET = "controlnet"
UPSCALING = "upscaling"
LORA = "lora"

# Every capability the catalog can name. Order is the display order.
MODEL_CAPABILITIES = (
    TEXT_GENERATION, VISION_UNDERSTANDING, IMAGE_GENERATION, IMAGE_EDITING,
    MULTI_IMAGE_EDITING, INPAINTING, CONTROLNET, UPSCALING, LORA,
)

MODALITIES = ("text", "image", "audio")


class Runtime:
    def __init__(self, runtimes_id: str, modality: str, capabilities,
                 installer=None):
        self.id = runtimes_id
        self.modality = modality
        self.capabilities = frozenset(capabilities)
        # module of local_llm that installs this runtime on demand; None for
        # runtimes that are part of the application's own environment
        self.installer = installer

    def supports(self, *capabilities) -> bool:
        return self.capabilities >= set(capabilities)


RUNTIMES = {
    "mlx-lm": Runtime(
        "mlx-lm", "text", (TEXT_GENERATION, VISION_UNDERSTANDING)),
    "llama.cpp": Runtime(
        "llama.cpp", "text", (TEXT_GENERATION, VISION_UNDERSTANDING)),
    "mflux": Runtime(
        "mflux", "image",
        (IMAGE_GENERATION, IMAGE_EDITING, MULTI_IMAGE_EDITING, INPAINTING,
         CONTROLNET, UPSCALING, LORA),
        installer="mflux_runtime"),
}


def capabilities(runtimes_id: str, model_capabilities) -> list[str]:
    """What a model can do on a runtime: the model's claims that the runtime
    can actually serve, in MODEL_CAPABILITIES order. A claim the runtime
    cannot honour is dropped rather than shown."""
    runtime = RUNTIMES.get(runtimes_id)
    allowed = runtime.capabilities if runtime else frozenset()
    claimed = set(model_capabilities or ()) & allowed
    return [c for c in MODEL_CAPABILITIES if c in claimed]


def modality(runtimes_id: str) -> str:
    runtime = RUNTIMES.get(runtimes_id)
    return runtime.modality if runtime else "text"


def is_image(capability_list) -> bool:
    return bool(set(capability_list or ()) & {
        IMAGE_GENERATION, IMAGE_EDITING, MULTI_IMAGE_EDITING, INPAINTING,
        UPSCALING})
