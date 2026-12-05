"""Memory for image models: what a checkpoint needs, and whether it may be
loaded next to the text models that are already running.

Pure functions over bytes; nothing here touches the machine. The figures are
estimates and are labelled as such — `Estimate` carries the measured peak of
earlier generations next to them when the history has one.

Three numbers describe a (checkpoint, quantization, resolution):

load peak     MFLUX maps the weights lazily and quantizes on first use:
              `WeightApplier.apply_and_quantize` calls `model.update()` with a
              component's unquantized weights and then `nn.quantize()` on top,
              so while that component first materializes both copies are
              resident. The peak therefore is the largest quantizable component
              twice over (unquantized plus quantized) next to the other
              components at their level, plus a small overhead — calibrated
              against the FLUX 3 figures the MFLUX README publishes (q8 22.8 GB,
              q4 18.5 GB, q6 20.6 GB measured; this model gives 23.5, 18.5 and
              21.0). Measured on an M5 Max with FLUX.2 klein 4B through the real
              worker it is an upper bound (q4: estimated 14.2, measured 10.2 GiB
              at 1024×1024). A measured run replaces it; a checkpoint that is
              already quantized loads at its stored size.
resident      what stays in memory after the load: each component's size times
              the level's bytes-per-value ratio (mlx groups of 64 with an fp32
              scale and zero), for the components the variant quantizes.
generation    resident plus an activation allowance that grows linearly with
peak          pixel count. The allowance per family is calibrated from the
              peaks the MFLUX READMEs publish; the default is conservative.

No token-per-second heuristic is involved anywhere.
"""
from dataclasses import dataclass

from . import image_models
from .image_models import QUANT_RATIO, UPSCALE

GB = 1024 ** 3
MB = 1024 ** 2
LOAD_OVERHEAD = int(1.0 * GB)        # transient copies while layers quantize
OS_BASELINE = int(6.0 * GB)          # macOS plus ordinary apps, for min-RAM
DEFAULT_MARGIN_FRACTION = 0.10
DEFAULT_MARGIN_FLOOR = int(4.0 * GB)
MEGAPIXEL = 1024 * 1024
PRESSURE_FRACTION = 0.15             # less free than this after a load: warn
REFERENCE_BYTES = int(0.25 * GB)     # VAE encode of each extra reference

POLICIES = ("concurrent", "exclusive", "manual")
DEFAULT_POLICY = "concurrent"


@dataclass(frozen=True)
class Weights:
    transformer: int = 0
    text_encoder: int = 0
    vae: int = 0
    other: int = 0

    @property
    def total(self) -> int:
        return self.transformer + self.text_encoder + self.vae + self.other

    def by_component(self, component: str) -> int:
        return getattr(self, component, 0) if component != "other" else self.other


@dataclass(frozen=True)
class Estimate:
    quantize: int | None
    width: int
    height: int
    disk_bytes: int             # the checkpoint on disk
    load_peak_bytes: int        # while the weights are read and quantized
    resident_bytes: int         # weights that stay loaded
    overhead_bytes: int         # activations, VAE decode, MLX cache
    generation_peak_bytes: int  # resident + overhead
    measured_peak_bytes: int | None = None   # an earlier real generation
    min_ram_bytes: int = 0      # load peak + OS baseline
    estimated: bool = True      # False once a measurement replaced the estimate

    def as_dict(self) -> dict:
        return {
            "quantize": self.quantize, "width": self.width, "height": self.height,
            "disk_bytes": self.disk_bytes, "load_peak_bytes": self.load_peak_bytes,
            "resident_bytes": self.resident_bytes, "overhead_bytes": self.overhead_bytes,
            "generation_peak_bytes": self.generation_peak_bytes,
            "measured_peak_bytes": self.measured_peak_bytes,
            "min_ram_bytes": self.min_ram_bytes, "estimated": self.estimated}


def weights_from_files(files: dict) -> Weights:
    out = Weights()
    parts = {c: 0 for c in ("transformer", "text_encoder", "vae", "other")}
    for name, size in (files or {}).items():
        parts[image_models.component_of(name)] += int(size)
    return Weights(**parts)


def effective_level(model: image_models.ImageModel, quantize: int | None) -> int | None:
    """The level that will actually be applied: a checkpoint that is already
    quantized on disk is loaded as it is."""
    return None if model.stored_quantize else quantize


def estimate(model: image_models.ImageModel, variant: str,
             quantize: int | None, width: int, height: int,
             files: dict, references: int = 0,
             measured: tuple[int, int, int] | None = None) -> Estimate:
    """`files`: {name: bytes} of the checkpoint (Hub listing or local disk).
    `measured`: (peak bytes, width, height) of an earlier generation with the
    same checkpoint and level, when the history has one."""
    weights = weights_from_files(files)
    level = effective_level(model, quantize)
    if model.stored_quantize:
        load_peak = weights.total + LOAD_OVERHEAD // 2
        resident = weights.total
    else:
        quantizable = model.quantizable(variant)
        parts = [("transformer", weights.transformer), ("text_encoder", weights.text_encoder),
                 ("vae", weights.vae)]
        resident = sum(size * QUANT_RATIO[level] if c in quantizable else size
                       for c, size in parts) + weights.other
        # the component being quantized holds both copies at once
        loads = {c: size * (1 + QUANT_RATIO[level]) if c in quantizable and level
                 else size for c, size in parts}
        biggest = max(loads, key=loads.get)
        rest = sum(size * QUANT_RATIO[level] if c in quantizable else size
                   for c, size in parts if c != biggest)
        load_peak = loads[biggest] + rest + weights.other + LOAD_OVERHEAD
        load_peak = max(load_peak, int(resident))
    base, per_mp = model.overhead_gb
    megapixels = max(0.25, width * height / MEGAPIXEL)
    if variant == UPSCALE:
        # the cost follows the pixels SeedVR2 writes, not the input image
        megapixels = max(1.0, megapixels)
    overhead = int((base + per_mp * megapixels) * GB) + max(0, references) * REFERENCE_BYTES
    peak = resident + overhead
    measured_peak = None
    if measured and measured[0] > 0 and measured[1] >= width and measured[2] >= height:
        # a completed run covers the first materialization as well, so its
        # peak bounds the load peak too
        measured_peak = measured[0]
        peak = max(resident, measured_peak)
        load_peak = min(load_peak, peak)
    return Estimate(
        quantize=level, width=width, height=height, disk_bytes=weights.total,
        load_peak_bytes=int(load_peak), resident_bytes=int(resident),
        overhead_bytes=int(overhead), generation_peak_bytes=int(peak),
        measured_peak_bytes=measured_peak,
        min_ram_bytes=int(load_peak) + OS_BASELINE,
        estimated=measured_peak is None)


# --- the decision ---------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    allowed: bool
    needs_unload: bool = False   # only with the exclusive policy
    force_required: bool = False # only with the manual policy
    warn: bool = False           # fits, but leaves little memory
    reason: str = ""
    need_bytes: int = 0
    free_bytes: int = 0
    shortfall_bytes: int = 0

    def as_dict(self) -> dict:
        return {"allowed": self.allowed, "needs_unload": self.needs_unload,
                "force_required": self.force_required, "warn": self.warn,
                "reason": self.reason, "need_bytes": self.need_bytes,
                "free_bytes": self.free_bytes, "shortfall_bytes": self.shortfall_bytes}


@dataclass(frozen=True)
class Machine:
    """What the rest of the system occupies right now."""
    total_bytes: int
    available_bytes: int
    margin_bytes: int = 0
    llm_reserve_bytes: int = 0     # KV and prompt cache a text model may still grow
    llm_reclaimable_bytes: int = 0 # RSS of the text models an unload would free
    llm_active: bool = False       # a text request is generating or prefilling
    policy: str = DEFAULT_POLICY

    @staticmethod
    def margin_for(total_bytes: int, configured: int | None = None) -> int:
        if configured is not None:
            return max(0, int(configured))
        return max(DEFAULT_MARGIN_FLOOR, int(total_bytes * DEFAULT_MARGIN_FRACTION))


def decide(machine: Machine, est: Estimate, already_loaded: bool = False,
           force: bool = False) -> Decision:
    """May this model be loaded for a generation of est.width × est.height?

    already_loaded: the same checkpoint and level sit in the worker, so only
    the activation overhead is new. force: the user confirmed an unsafe load
    by hand (manual policy)."""
    if machine.policy not in POLICIES:
        raise ValueError(f"unknown resource policy: {machine.policy}")
    need = est.overhead_bytes if already_loaded else max(est.load_peak_bytes,
                                                         est.generation_peak_bytes)
    free = machine.available_bytes - machine.margin_bytes - machine.llm_reserve_bytes
    fits = need <= free
    warn = fits and free - need < machine.total_bytes * PRESSURE_FRACTION
    if fits:
        return Decision(True, warn=warn, need_bytes=need, free_bytes=free)
    if already_loaded:
        # nothing to unload on our side would help: the weights are resident
        shortfall = need - free
        if machine.policy == "manual" and force:
            return Decision(True, force_required=True, warn=True, need_bytes=need,
                            free_bytes=free, shortfall_bytes=shortfall,
                            reason="loaded against the memory budget by hand")
        return Decision(False, need_bytes=need, free_bytes=free,
                        shortfall_bytes=shortfall,
                        reason="not enough free memory for this resolution")
    with_llm = free + machine.llm_reclaimable_bytes
    if machine.policy == "exclusive" and machine.llm_reclaimable_bytes:
        if machine.llm_active:
            return Decision(False, need_bytes=need, free_bytes=free,
                            shortfall_bytes=need - free,
                            reason="the text model is answering a request; unload it"
                                   " or wait for it to finish")
        if need <= with_llm:
            return Decision(True, needs_unload=True, warn=True, need_bytes=need,
                            free_bytes=with_llm,
                            reason="unload the text model first (exclusive policy)")
    shortfall = need - with_llm
    if machine.policy == "manual" and force:
        return Decision(True, force_required=True, warn=True, need_bytes=need,
                        free_bytes=free, shortfall_bytes=need - free,
                        reason="loaded against the memory budget by hand")
    hint = ("; loading anyway needs a manual confirmation" if machine.policy == "manual"
            else "; the exclusive policy could unload the text model first"
            if machine.llm_reclaimable_bytes and machine.policy == "concurrent"
            else "")
    return Decision(False, force_required=machine.policy == "manual",
                    need_bytes=need, free_bytes=free,
                    shortfall_bytes=max(0, shortfall),
                    reason=f"needs {gib(need)} free, {gib(max(0, free))} available{hint}")


def gib(n: int | float) -> str:
    return f"{n / GB:.1f} GB"
