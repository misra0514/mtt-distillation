"""Stage 1+3 convolution with independent FWD and DBWD input buffers."""

from dataclasses import dataclass, field, replace
from random import Random
from statistics import median
from typing import Optional

import torch
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

from . import _flexconv13_kernels as kernels
from . import grouped_conv_double_bwd as dbwd

_DENSE_3X3 = (3, 3, 1, 1, 1, 1, 1, 1)
_STRIDE2_3X3 = (3, 3, 2, 2, 1, 1, 1, 1)
_WINOGRAD_FWD = {"standalone_f2": 2, "standalone_f4": 4}


@dataclass(frozen=True)
class _Workload:
    signature: dbwd.ConvDoubleBackwardSignature
    fwd_groups: int
    fwd_bias: bool
    fwd_precision: str
    fwd_workspace_mb: float
    requested_fwd: str
    requested_dbwd: str
    device: torch.device
    alignment: tuple
    torch_flags: tuple

    @property
    def geometry(self):
        return (*self.signature.shape[6:8], *self.signature.convolution)


@dataclass(frozen=True)
class FlexConv13Plan:
    """Measured route and reusable launch metadata for one workload."""

    _workload: _Workload = field(repr=False)
    dbwd_algorithm: str
    fwd_algorithm: str
    dbwd_plan: Optional[kernels.OriginalPlan] = None
    fused_plan: Optional[kernels.ForwardPlan] = None
    serial_ms: Optional[float] = None
    selected_ms: Optional[float] = None
    _configs: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def execution(self):
        return "serial" if self.fused_plan is None else "fused"


def _describe(inputs, stride, padding, dilation, precision, fwd_precision,
              workspace_mb, fwd_workspace_mb, fwd_algorithm, dbwd_algorithm):
    xf, wf, bf, x, w, ggI, ggW, gO, ggb = inputs
    if any(t.ndim != 5 for t in (xf, wf, x, w, gO)):
        raise ValueError("expected 5D group-first inputs, weights and gO")
    gf = xf.shape[0]
    if (gf < 1 or xf.shape[1:] != x.shape[1:] or wf.shape != (gf, *w.shape[1:])
            or (bf is not None and bf.shape != (gf, w.shape[1]))):
        raise ValueError("FWD and DBWD must share per-group convolution geometry")
    present = [t for t in inputs if t is not None]
    if any(not t.is_cuda or t.device != x.device or t.dtype != x.dtype or not t.is_contiguous()
           for t in present):
        raise ValueError("expected contiguous tensors on one CUDA device with a common dtype")
    if workspace_mb < 0 or fwd_workspace_mb < 0:
        raise ValueError("workspace limits must be nonnegative")
    fwd_precision = precision if fwd_precision is None else fwd_precision
    if precision not in ("ieee", "tf32", "tf32x3") or fwd_precision not in ("ieee", "tf32", "tf32x3"):
        raise ValueError("expected ieee, tf32 or tf32x3 precision")
    sig = dbwd.convolution_double_backward_signature(
        ggI, ggW, ggb, gO, w, x, stride, padding, dilation, False, 0, 1, (True, True, True),
        precision=precision, workspace_limit_mb=workspace_mb,
    )
    return _Workload(
        sig, gf, bf is not None, fwd_precision, fwd_workspace_mb, fwd_algorithm, dbwd_algorithm,
        x.device, tuple(t.data_ptr() % 16 for t in present),
        (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32,
         torch.backends.cudnn.enabled, torch.backends.cudnn.allow_tf32, torch.is_autocast_enabled()),
    )


def _supports_winograd_fwd(workload, tile):
    _, _, c, _, _, o, _, _, _, _ = workload.signature.shape
    scratch = (tile + 2) ** 2 * 4 * (c * o + 32 * (c + o))
    return (workload.geometry == _DENSE_3X3 and workload.signature.dtype == "torch.float32"
            and workload.fwd_precision in ("ieee", "tf32x3")
            and scratch <= workload.fwd_workspace_mb * 1024**2)


def _default_serial(workload):
    route = workload.requested_dbwd
    if route == "auto":
        route = dbwd.select_convolution_double_backward_algorithm(workload.signature)
    forward = workload.requested_fwd
    if forward == "auto":
        forward = "image_tile"
        if route.startswith("winograd_f4") and _supports_winograd_fwd(workload, 4):
            forward = "standalone_f4"
        elif route in ("winograd_exact", "winograd_weight") and _supports_winograd_fwd(workload, 2):
            forward = "standalone_f2"
    return FlexConv13Plan(workload, route, forward)


def _forward_into(x, weight, bias, out, plan):
    workload = plan._workload
    precision, budget = workload.fwd_precision, workload.fwd_workspace_mb
    algorithm = plan.fwd_algorithm
    if algorithm in _WINOGRAD_FWD:
        tile = _WINOGRAD_FWD[algorithm]
        if not _supports_winograd_fwd(workload, tile):
            raise ValueError("standalone Winograd FWD requires FP32 3x3/s1/p1/d1 and sufficient workspace")
        return kernels.winograd_forward(
            x, weight, bias, tile=tile, precision=precision, workspace_mb=budget, out=out,
        )
    if algorithm == "packed_stride2":
        if workload.geometry != _STRIDE2_3X3 or x.dtype != torch.float32:
            raise ValueError("packed stride-2 FWD requires FP32 3x3/s2/p1/d1")
        return kernels.packed_stride2_forward(
            x, weight, bias, precision=precision, workspace_mb=budget, out=out,
        )
    sh, sw, ph, pw, dh, dw = workload.signature.convolution
    return kernels.conv2d_group_first(
        x, weight, bias, (sh, sw), (ph, pw), (dh, dw), precision,
        algorithm=algorithm, workspace_mb=budget, out=out,
    )


def _execute(inputs, plan):
    xf, wf, bf, x, w, ggI, ggW, gO, ggb = inputs
    workload = plan._workload
    sig = workload.signature
    workspace_mb = sig.workspace_bytes / 1024**2
    if plan.fused_plan is not None:
        return kernels.fused_forward_dbwd(
            *inputs, plan=plan.dbwd_plan, fwd=plan.fused_plan,
            precision=sig.precision, fwd_precision=workload.fwd_precision,
            workspace_mb=workspace_mb, configs=plan._configs,
        )

    sh, sw, ph, pw, dh, dw = sig.convolution
    gf = workload.fwd_groups
    with torch.cuda.device(x.device):
        mixed_y = gO.new_empty((gf + x.shape[0], *gO.shape[1:]))
        o, gg_o = mixed_y[:gf], mixed_y[gf:]
        dispatch = kernels.serial_dbwd_dispatch(gO, gg_o, plan.dbwd_plan)
        ddout, gi, gw = dispatch(
            ggI, ggW, ggb, gO, w, x, (sh, sw), (ph, pw), (dh, dw),
            False, 0, 1, (True, True, True), precision=sig.precision,
            workspace_limit_mb=workspace_mb, algorithm=plan.dbwd_algorithm,
        )
        if ddout is None:
            gg_o.zero_()
        elif ddout is not gg_o:
            gg_o.copy_(ddout)
            del ddout
        _forward_into(xf, wf, bf, o, plan)
    return mixed_y, gi, gw


@torch.no_grad()
def flexconv13_triton(
        x_fwd, weight_fwd, bias_fwd, x_dbwd, weight_dbwd, ggI, ggW, gO, ggb=None, *,
        stride=1, padding=1, dilation=1, precision="tf32x3", fwd_precision=None,
        workspace_mb=128, fwd_workspace_mb=256, fwd_algorithm="auto", dbwd_algorithm="auto",
        plan=None):
    """Return (packed [O | ggO], gI, gW) from separate contiguous 5D inputs.

    x_dbwd is the saved primal input. ggI is the DBWD input tangent. FWD and
    DBWD group counts can differ on the serial path. Supply a plan from
    tune_flexconv13_triton to use a measured route on its matching workload.
    The packed output is [G_fwd + G_dbwd, B, O, P, Q], with FWD groups first.
    Slice it to get views of O and ggO. An absent ggO is zero-filled.
    """
    inputs = (x_fwd, weight_fwd, bias_fwd, x_dbwd, weight_dbwd, ggI, ggW, gO, ggb)
    workload = _describe(inputs, stride, padding, dilation, precision, fwd_precision,
                         workspace_mb, fwd_workspace_mb, fwd_algorithm, dbwd_algorithm)
    if plan is None or plan._workload != workload:
        plan = _default_serial(workload)
    return _execute(inputs, plan)


def _candidates(inputs, baseline):
    workload = baseline._workload
    sig = workload.signature
    names = [baseline.fwd_algorithm]
    if workload.requested_fwd == "auto":
        names.extend(kernels.benchmark_algorithms(*sig.shape[-2:], inputs[0].dtype,
                                                  workload.fwd_precision))
        names.extend(name for name, tile in _WINOGRAD_FWD.items() if _supports_winograd_fwd(workload, tile))
        if workload.geometry == _STRIDE2_3X3 and sig.dtype == "torch.float32":
            names.append("packed_stride2")
    names = tuple(dict.fromkeys(names))
    for name in names:
        if name != baseline.fwd_algorithm:
            yield replace(baseline, fwd_algorithm=name)

    if (workload.geometry not in (_DENSE_3X3, _STRIDE2_3X3) or sig.dtype != "torch.float32"
            or not all(sig.optional_inputs[:2]) or sig.precision not in ("ieee", "tf32x3")):
        return
    try:
        native = kernels.original_plan(sig, baseline.dbwd_algorithm)
    except ValueError:
        return
    if native.driver == "_f4_large_batch":
        wave = kernels.alternate_f4_plan(native, sig.workspace_bytes)
        if wave is not None:
            for name in names:
                yield replace(baseline, fwd_algorithm=name, dbwd_plan=wave)

    if (workload.fwd_groups != sig.shape[0]
            or workload.fwd_precision not in ("ieee", "tf32x3")):
        return
    if native.planes == 1:
        settings = (("direct_fwd", "aligned"), ("packed_stride2", "aligned"))
    else:
        name = "standalone_f2" if native.planes == 16 else "standalone_f4"
        settings = ((name, "aligned"), (name, "transform"))
    for name, mode in settings:
        if workload.requested_fwd not in ("auto", name):
            continue
        try:
            forward = kernels.forward_plan(native, name, workload.fwd_workspace_mb, mode=mode)
        except ValueError:
            continue
        yield replace(baseline, fwd_algorithm=name, dbwd_plan=native, fused_plan=forward, _configs={})


def _sample(tensor):
    if tensor is None:
        return None
    flat = tensor.view(-1)
    step = max(1, (flat.numel() + 65535) // 65536)
    return flat[::step]


def _output_parts(output, fwd_groups):
    packed, gi, gw = output
    return packed[:fwd_groups], packed[fwd_groups:], gi, gw


def _matches(output, reference):
    for value, target in zip(output, reference):
        if value is None or target is None:
            if value is not target:
                return False
            continue
        sample = _sample(value).float()
        diff = sample - target
        rel = torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(target).clamp_min(1e-12)
        scaled = diff.abs().max() / target.abs().max().clamp_min(1e-12)
        if not bool(((rel <= 5e-4) & (scaled <= 5e-3)).item()):
            return False
    return True


def _event_ms(inputs, plan, iterations):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        _execute(inputs, plan)
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / iterations


@torch.no_grad()
def tune_flexconv13_triton(
        x_fwd, weight_fwd, bias_fwd, x_dbwd, weight_dbwd, ggI, ggW, gO, ggb=None, *,
        stride=1, padding=1, dilation=1, precision="tf32x3", fwd_precision=None,
        workspace_mb=128, fwd_workspace_mb=256, fwd_algorithm="auto", dbwd_algorithm="auto",
        rounds=5, iterations=3):
    """Measure complete operators once with representative separate inputs.

    Compare against the fastest measured serial plan. A fused candidate must
    pass sampled numerical checks and beat that serial plan in every round.
    """
    if rounds < 1 or iterations < 1:
        raise ValueError("rounds and iterations must be positive")
    inputs = (x_fwd, weight_fwd, bias_fwd, x_dbwd, weight_dbwd, ggI, ggW, gO, ggb)
    workload = _describe(inputs, stride, padding, dilation, precision, fwd_precision,
                         workspace_mb, fwd_workspace_mb, fwd_algorithm, dbwd_algorithm)
    baseline = _default_serial(workload)
    with torch.cuda.device(x_dbwd.device):
        output = _execute(inputs, baseline)
        reference = tuple(None if t is None else _sample(t).float().clone()
                          for t in _output_parts(output, workload.fwd_groups))
        del output
        candidates = [baseline]
        for candidate in _candidates(inputs, baseline):
            try:
                output = _execute(inputs, candidate)
                if _matches(_output_parts(output, workload.fwd_groups), reference):
                    candidates.append(candidate)
            except (ValueError, CompilationError, OutOfResources, torch.cuda.OutOfMemoryError):
                continue
            finally:
                output = None
        del reference
        torch.cuda.synchronize(x_dbwd.device)
        rng = Random(13)
        samples = [[] for _ in candidates]
        for _ in range(rounds):
            order = list(range(len(candidates)))
            rng.shuffle(order)
            for i in order:
                samples[i].append(_event_ms(inputs, candidates[i], iterations))

    times = [median(values) for values in samples]
    serial = min((i for i, candidate in enumerate(candidates) if candidate.execution == "serial"),
                 key=times.__getitem__)
    wins = [i for i, candidate in enumerate(candidates)
            if candidate.execution == "fused" and all(a < b for a, b in zip(samples[i], samples[serial]))]
    selected = min(wins, key=times.__getitem__) if wins else serial
    return replace(candidates[selected], serial_ms=times[serial], selected_ms=times[selected])
