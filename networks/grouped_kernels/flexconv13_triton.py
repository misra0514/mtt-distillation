"""Stage 1+3 convolution with independent FWD and DBWD buffers.

The legacy flexconv13_triton/tune_flexconv13_triton entry points retain their
packed-output API. The new flex_conv_13 writes separate caller-owned outputs;
prepare_flex_conv_13 selects the measured route using those actual buffers.
No tensor role mask is required here: the caller passes FWD and DBWD views in
their correct argument positions. Tensor contents may change between calls,
but a measured plan must match geometry, precision, flags and alignment.

The separate-output API omits gW computation when out_gW is None. This path
explicitly computes ggO and gI from forward and input-gradient launchers;
it never invokes a complete DBWD provider. The legacy packed-output API and
calls supplying out_gW retain the original complete DBWD algorithms.
"""

from dataclasses import dataclass, field, replace
from math import isfinite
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
SUPPORTS_GW_ELISION = True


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
    execution_api: str = "legacy"
    output_alignment: tuple = ()
    dbwd_output_mask: tuple = (True, True, True)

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
    partial_ggo_algorithm: Optional[str] = None
    partial_gi_algorithm: Optional[str] = None
    _configs: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def execution(self):
        return "serial" if self.fused_plan is None else "fused"


def _describe(inputs, stride, padding, dilation, precision, fwd_precision,
              workspace_mb, fwd_workspace_mb, fwd_algorithm, dbwd_algorithm,
              *, dbwd_output_mask=(True, True, True)):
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
        ggI, ggW, ggb, gO, w, x, stride, padding, dilation, False, 0, 1, dbwd_output_mask,
        precision=precision, workspace_limit_mb=workspace_mb,
    )
    return _Workload(
        sig, gf, bf is not None, fwd_precision, fwd_workspace_mb, fwd_algorithm, dbwd_algorithm,
        x.device, tuple(t.data_ptr() % 16 for t in present),
        (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32,
         torch.backends.cudnn.enabled, torch.backends.cudnn.allow_tf32, torch.is_autocast_enabled()),
        dbwd_output_mask=dbwd_output_mask,
    )


def _supports_winograd_fwd(workload, tile):
    _, _, c, _, _, o, _, _, _, _ = workload.signature.shape
    scratch = (tile + 2) ** 2 * 4 * (c * o + 32 * (c + o))
    return (workload.geometry == _DENSE_3X3 and workload.signature.dtype == "torch.float32"
            and workload.fwd_precision in ("ieee", "tf32x3")
            and scratch <= workload.fwd_workspace_mb * 1024**2)


def _default_serial(workload):
    if not workload.dbwd_output_mask[2]:
        return _default_partial(workload)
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


def _default_partial(workload):
    """Select only algorithms whose implementation has no weight gradient."""
    requested = workload.requested_dbwd
    if requested in ("auto", "implicit"):
        ggo = "image_tile"
    elif requested in ("winograd_exact", "winograd_weight"):
        ggo = "standalone_f2"
    elif requested in ("winograd_f4_tc", "winograd_f4_wide", "winograd_f4_large_batch"):
        ggo = "standalone_f4"
    elif requested.startswith("stride2_"):
        ggo = "packed_stride2"
    else:
        raise ValueError("The gW-free Conv13 path supports auto, implicit, Winograd, "
                         "or stride2 DBWD families; supply out_gW for a legacy provider")
    if not _supports_partial_ggo(workload, ggo):
        raise ValueError(f"The gW-free ggO algorithm {ggo!r} does not fit this precision/geometry/budget")
    forward = workload.requested_fwd
    if forward == "auto":
        forward = "image_tile"
        if ggo in _WINOGRAD_FWD and _supports_winograd_fwd(workload, _WINOGRAD_FWD[ggo]):
            forward = ggo
    gi = "implicit" if workload.signature.dtype == "torch.float32" else "torch_input"
    return FlexConv13Plan(workload, "partial_outputs", forward,
                          partial_ggo_algorithm=ggo, partial_gi_algorithm=gi)


def _partial_output_bytes(workload):
    g, b, _, _, _, o, _, _, p, q = workload.signature.shape
    element_size = 4 if workload.signature.dtype == "torch.float32" else 2
    return g * b * o * p * q * element_size


def _supports_partial_ggo(workload, algorithm):
    if algorithm in ("image_tile", "batch_tile"):
        # The direct second term accumulates into ggO, with no output temporary.
        return True
    sig = workload.signature
    both_terms = all(sig.optional_inputs[:2])
    budget = sig.workspace_bytes - (_partial_output_bytes(workload) if both_terms else 0)
    if budget < 0:
        return False
    old_workload = replace(workload, fwd_precision=sig.precision,
                           fwd_workspace_mb=budget / 1024**2)
    if algorithm in _WINOGRAD_FWD:
        return _supports_winograd_fwd(old_workload, _WINOGRAD_FWD[algorithm])
    if algorithm == "packed_stride2":
        return workload.geometry == _STRIDE2_3X3 and sig.dtype == "torch.float32" and budget > 0
    return algorithm in kernels.benchmark_algorithms(*sig.shape[-2:],
                                                      getattr(torch, sig.dtype.split('.')[-1]), sig.precision)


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
    if plan is not None and plan._workload.execution_api != "legacy":
        raise ValueError("An into-style plan cannot be used by the legacy packed-output API")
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
    if not workload.dbwd_output_mask[2]:
        # Retain the existing forward candidate count. When both choices are
        # automatic, compare the same valid family on FWD and ggO instead of
        # creating a Cartesian product of independent tuning searches.
        partial_candidates = [baseline]
        for name in names:
            if name == baseline.fwd_algorithm:
                continue
            ggo = baseline.partial_ggo_algorithm
            if workload.requested_dbwd == "auto" and _supports_partial_ggo(workload, name):
                ggo = name
            candidate = replace(baseline, fwd_algorithm=name, partial_ggo_algorithm=ggo)
            partial_candidates.append(candidate)
            yield candidate
        if (inputs[6] is not None and workload.geometry == _DENSE_3X3
                and sig.dtype == "torch.float32" and sig.precision != "tf32"
                and min(sig.shape[3:5]) >= 2):
            # Metadata-only budget query. The candidate is then measured and
            # checked against the same complete partial baseline as the others.
            try:
                required = kernels.partial_input_workspace_bytes(
                    inputs[3], inputs[6], inputs[7], sig.convolution,
                    sig.precision, "winograd_f4")
            except ValueError:
                # A valid implicit workload may exceed the F4 fixed-state
                # budget. In that case keep the already measured candidates.
                required = None
            if required is not None and required <= sig.workspace_bytes:
                for candidate in partial_candidates:
                    yield replace(candidate, partial_gi_algorithm="winograd_f4")
        return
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


def _tensor_range(tensor):
    """Byte interval for a previously validated contiguous tensor/view."""
    begin = tensor.data_ptr()
    return begin, begin + tensor.numel() * tensor.element_size()


def _overlap(left, right):
    return max(left[0], right[0]) < min(left[1], right[1])


def _validate_into_arguments(inputs, outputs, stride, padding, dilation,
                             workspace_mb, fwd_workspace_mb):
    """Validate every source and destination before a kernel can write output.

    Input storage aliases are permitted. The native allocation redirector
    needs distinct Tensor objects for its gO/X/W output roles. Output ranges
    must be disjoint from all live inputs and from each other. Different
    nonoverlapping views of one allocation are valid, including cohort slots.
    """
    xf, wf, bf, x, w, ggi, ggw, go, ggb = inputs
    bound_sources = [go, x] + ([] if outputs[3] is None else [w])
    if any(source is previous for i, source in enumerate(bound_sources)
           for previous in bound_sources[:i]):
        raise ValueError("gO/X/W output roles require distinct source Tensor objects")
    if any(t is None or t.ndim != 5 for t in (xf, wf, x, w, go)):
        raise ValueError("Expected 5D group-first inputs, weights and gO")
    gd, batch, channels, height, width = x.shape
    groups_w, channels_out, channels_w, kh, kw = w.shape
    gf = xf.shape[0]
    if (min(*xf.shape, *wf.shape, *x.shape, *w.shape, *go.shape) < 1
            or (gd, channels) != (groups_w, channels_w)
            or xf.shape[1:] != x.shape[1:]
            or tuple(wf.shape) != (gf, channels_out, channels, kh, kw)):
        raise ValueError("FWD and DBWD need positive, matching per-group convolution geometry")
    sh, sw = kernels.pair(stride)
    ph, pw = kernels.pair(padding)
    dh, dw = kernels.pair(dilation)
    if min(sh, sw, dh, dw) <= 0 or min(ph, pw) < 0:
        raise ValueError("Invalid stride, padding or dilation")
    ho = (height + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    wo = (width + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if min(ho, wo) <= 0 or tuple(go.shape) != (gd, batch, channels_out, ho, wo):
        raise ValueError("gO shape must match the convolution output geometry")
    optional_shapes = (
        ("bias_fwd", bf, (gf, channels_out)),
        ("ggI", ggi, tuple(x.shape)),
        ("ggW", ggw, tuple(w.shape)),
        ("ggb", ggb, (gd, channels_out)),
    )
    for name, tensor, shape in optional_shapes:
        if tensor is not None and tuple(tensor.shape) != shape:
            raise ValueError(f"{name} must have shape {shape}")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("FlexConv13 supports float16, bfloat16 and float32 inputs")
    present_inputs = [tensor for tensor in inputs if tensor is not None]
    for tensor in present_inputs:
        if (not tensor.is_cuda or tensor.device != x.device or tensor.dtype != x.dtype
                or not tensor.is_contiguous()):
            raise ValueError("Inputs must be contiguous CUDA tensors on one device and dtype")
    if max(t.numel() for t in present_inputs) >= 2**30 or max(gf, gd) * batch > 65535:
        raise ValueError("Shape exceeds the native conservative indexing/grid limits")
    for name, value in (("workspace_mb", workspace_mb), ("fwd_workspace_mb", fwd_workspace_mb)):
        if not isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    expected = (
        ("out_o", (gf, batch, channels_out, ho, wo)),
        ("out_ggO", tuple(go.shape)),
        ("out_gI", tuple(x.shape)),
        ("out_gW", tuple(w.shape)),
    )
    present_outputs = []
    for index, (tensor, (name, shape)) in enumerate(zip(outputs, expected)):
        if tensor is None:
            if index != 3:
                raise ValueError(f"{name} is a required preallocated output")
            continue
        if (tuple(tensor.shape) != shape or tensor.device != x.device
                or tensor.dtype != x.dtype or not tensor.is_contiguous()):
            raise ValueError(f"{name} must be contiguous {shape} on the input device and dtype")
        if tensor.numel() >= 2**30:
            raise ValueError(f"{name} exceeds the conservative indexing limit")
        if tensor.requires_grad:
            raise ValueError(f"{name} must be a non-autograd workspace tensor")
        present_outputs.append((name, tensor))
    input_ranges = [_tensor_range(tensor) for tensor in present_inputs]
    output_ranges = []
    for name, tensor in present_outputs:
        interval = _tensor_range(tensor)
        if any(_overlap(interval, source) for source in input_ranges):
            raise ValueError(f"{name} overlaps a live input")
        if any(_overlap(interval, previous) for previous in output_ranges):
            raise ValueError(f"{name} overlaps another output")
        output_ranges.append(interval)


def describe_flex_conv_13(
        x_fwd, weight_fwd, bias_fwd, x_dbwd, weight_dbwd, ggI, ggW, gO, ggb=None, *,
        out_o, out_ggO, out_gI, out_gW=None,
        stride=1, padding=1, dilation=1, precision="tf32x3", fwd_precision=None,
        workspace_mb=128, fwd_workspace_mb=256, fwd_algorithm="auto", dbwd_algorithm="auto",
        validate=True):
    """Validate into arguments and return their hashable plan/cache key.

    The key includes the native signature, FWD group count, precision/budgets,
    requested routes, CUDA device, input/output alignment and relevant PyTorch
    flags. It records neither tensor contents nor absolute addresses, so two
    alternating cohort views can reuse a plan when their workload is identical.
    """
    inputs = (x_fwd, weight_fwd, bias_fwd, x_dbwd, weight_dbwd, ggI, ggW, gO, ggb)
    outputs = (out_o, out_ggO, out_gI, out_gW)
    if validate:
        _validate_into_arguments(inputs, outputs, stride, padding, dilation,
                                 workspace_mb, fwd_workspace_mb)
    workload = _describe(inputs, stride, padding, dilation, precision, fwd_precision,
                         workspace_mb, fwd_workspace_mb, fwd_algorithm, dbwd_algorithm,
                         dbwd_output_mask=(True, True, out_gW is not None))
    return replace(workload, execution_api="into",
                   output_alignment=tuple(None if t is None else t.data_ptr() % 16
                                          for t in outputs))


def _execute_into(inputs, outputs, plan):
    """Run the requested derivative outputs with separate destinations."""
    xf, wf, bf, x, w, ggi, ggw, go, ggb = inputs
    out_o, out_ggo, out_gi, out_gw = outputs
    workload = plan._workload
    sig = workload.signature
    workspace_mb = sig.workspace_bytes / 1024**2
    if not workload.dbwd_output_mask[2]:
        return _execute_partial_into(inputs, outputs, plan)
    if plan.fused_plan is not None:
        return kernels.fused_forward_dbwd_into(
            *inputs, plan=plan.dbwd_plan, fwd=plan.fused_plan,
            precision=sig.precision, fwd_precision=workload.fwd_precision,
            workspace_mb=workspace_mb, configs=plan._configs,
            out_o=out_o, out_ggO=out_ggo, out_gI=out_gi, out_gW=out_gw,
        )
    sh, sw, ph, pw, dh, dw = sig.convolution
    with torch.cuda.device(x.device):
        dispatch = kernels.serial_dbwd_dispatch(
            go, out_ggo, plan.dbwd_plan, input=x, weight=w,
            out_gI=out_gi, out_gW=out_gw)
        ggo, gi, gw = dispatch(
            ggi, ggw, ggb, go, w, x, (sh, sw), (ph, pw), (dh, dw),
            False, 0, 1, (True, True, True), precision=sig.precision,
            workspace_limit_mb=workspace_mb, algorithm=plan.dbwd_algorithm,
        )
        ggo, gi, gw = kernels.finish_dbwd_outputs(
            ggo, gi, gw, out_ggO=out_ggo, out_gI=out_gi, out_gW=out_gw)
        _forward_into(xf, wf, bf, out_o, plan)
    return out_o, ggo, gi, gw


def _execute_partial_into(inputs, outputs, plan):
    """Compute O, ggO and gI explicitly, without allocating or computing gW."""
    xf, wf, bf, x, w, ggi, ggw, go, ggb = inputs
    out_o, out_ggo, out_gi, out_gw = outputs
    if out_gw is not None:
        raise ValueError("A gW-free Conv13 plan cannot write out_gW")
    workload, sig = plan._workload, plan._workload.signature
    budget = sig.workspace_bytes
    geometry = sig.convolution
    old_workload = replace(workload, fwd_precision=sig.precision,
                           fwd_workspace_mb=budget / 1024**2)
    old_plan = replace(plan, _workload=old_workload,
                       fwd_algorithm=plan.partial_ggo_algorithm)
    with torch.cuda.device(x.device):
        if ggw is None:
            out_gi.zero_()
        else:
            kernels.partial_input_gradient(
                x, ggw, go, out_gi, geometry, sig.precision, plan.partial_gi_algorithm)

        if ggi is None and ggw is None:
            out_ggo.zero_()
            if ggb is not None:
                out_ggo.add_(ggb[:, None, :, None, None])
        elif ggi is None:
            _forward_into(x, ggw, ggb, out_ggo, old_plan)
        elif ggw is None:
            _forward_into(ggi, w, ggb, out_ggo, old_plan)
        else:
            _forward_into(ggi, w, None, out_ggo, old_plan)
            if plan.partial_ggo_algorithm in ("image_tile", "batch_tile"):
                kernels.accumulate_direct_forward(
                    x, ggw, ggb, out_ggo, geometry, sig.precision,
                    algorithm=plan.partial_ggo_algorithm)
            else:
                # The existing Winograd/packed inverse kernels do not have an
                # add epilogue. Reserve their output temporary within the same
                # caller budget, then discard it before the new FWD phase.
                temp_bytes = go.numel() * go.element_size()
                if temp_bytes > budget:
                    raise ValueError("ggO temporary exceeds the DBWD workspace budget")
                temp = torch.empty_like(go)
                second_workload = replace(old_workload,
                                          fwd_workspace_mb=(budget - temp_bytes) / 1024**2)
                second_plan = replace(old_plan, _workload=second_workload)
                _forward_into(x, ggw, ggb, temp, second_plan)
                out_ggo.add_(temp)
                del temp
        _forward_into(xf, wf, bf, out_o, plan)
    return out_o, out_ggo, out_gi, None


@torch.no_grad()
def flex_conv_13(
        x_fwd, weight_fwd, bias_fwd, x_dbwd, weight_dbwd, ggI, ggW, gO, ggb=None, *,
        out_o, out_ggO, out_gI, out_gW=None,
        stride=1, padding=1, dilation=1, precision="tf32x3", fwd_precision=None,
        workspace_mb=128, fwd_workspace_mb=256, fwd_algorithm="auto", dbwd_algorithm="auto",
        plan=None):
    """Write Stage1+3 into separate persistent outputs and return None.

    x_fwd [J,B,C,H,W], weight_fwd [J,O,C,R,S], bias_fwd [J,O] or None;
    x_dbwd/ggI [D,B,C,H,W], weight_dbwd/ggW [D,O,C,R,S], gO [D,B,O,P,Q],
    ggb [D,O]. Optional DBWD seeds may be None. Both branches share per-group
    convolution geometry. No role mask or concatenation is needed in the kernel.

    out_o [J,B,O,P,Q], out_ggO [D,B,O,P,Q], out_gI [D,B,C,H,W] are required.
    out_gW [D,O,C,R,S] is optional. Omitting it disables gW computation and
    selects the explicit ggO/gI-only path; no complete DBWD kernel is called.
    ggI=None skips conv(ggI, weight), including a known-zero first-layer tangent.
    Missing mathematical outputs are written as zero in supplied destinations.

    Pass a plan from prepare_flex_conv_13 to use a measured route. plan=None
    uses a serial route for the requested outputs. An explicitly incompatible plan
    raises before any output is changed; it never silently becomes serial.
    """
    kwargs = dict(out_o=out_o, out_ggO=out_ggO, out_gI=out_gI, out_gW=out_gW,
                  stride=stride, padding=padding, dilation=dilation,
                  precision=precision, fwd_precision=fwd_precision,
                  workspace_mb=workspace_mb, fwd_workspace_mb=fwd_workspace_mb,
                  fwd_algorithm=fwd_algorithm, dbwd_algorithm=dbwd_algorithm)
    inputs = (x_fwd, weight_fwd, bias_fwd, x_dbwd, weight_dbwd, ggI, ggW, gO, ggb)
    workload = describe_flex_conv_13(*inputs, **kwargs)
    if plan is None:
        plan = _default_serial(workload)
    elif not isinstance(plan, FlexConv13Plan) or plan._workload != workload:
        raise ValueError("FlexConv13 plan does not match this into workload; prepare/cache a matching plan")
    _execute_into(inputs, (out_o, out_ggO, out_gI, out_gW), plan)


@torch.no_grad()
def execute_prepared_flex_conv_13(
        x_fwd, weight_fwd, bias_fwd, x_dbwd, weight_dbwd, ggI, ggW, gO, ggb=None, *,
        out_o, out_ggO, out_gI, out_gW=None, plan):
    """Trusted fixed-workspace launch after the caller matched a workload key.

    Unlike flex_conv_13 this entry does not repeat geometry/alias validation
    or reconstruct the key. The network adapter first calls describe with
    current shapes, precision flags and alignments, then selects that exact
    prepared plan. Every call still binds the current input/seed pointers.
    Public callers needing validation should use flex_conv_13 instead.
    """
    if not isinstance(plan, FlexConv13Plan) or plan._workload.execution_api != 'into':
        raise ValueError('A prepared separate-output Conv13 plan is required')
    if plan._workload.dbwd_output_mask[2] != (out_gW is not None):
        raise ValueError('Prepared Conv13 output requirements changed; prepare a matching plan')
    inputs = (x_fwd, weight_fwd, bias_fwd, x_dbwd, weight_dbwd, ggI, ggW, gO, ggb)
    _execute_into(inputs, (out_o, out_ggO, out_gI, out_gW), plan)


def _event_ms_into(inputs, outputs, plan, iterations):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        _execute_into(inputs, outputs, plan)
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / iterations


@torch.no_grad()
def prepare_flex_conv_13(
        x_fwd, weight_fwd, bias_fwd, x_dbwd, weight_dbwd, ggI, ggW, gO, ggb=None, *,
        out_o, out_ggO, out_gI, out_gW=None,
        stride=1, padding=1, dilation=1, precision="tf32x3", fwd_precision=None,
        workspace_mb=128, fwd_workspace_mb=256, fwd_algorithm="auto", dbwd_algorithm="auto",
        tune=True, rounds=5, iterations=3):
    """Prepare a plan for the actual independent input/output destinations.

    tune=False selects a serial route without executing it. Calls supplying
    out_gW preserve the original candidates and every-round fused win rule.
    Without out_gW, only ggO/gI launchers are compared: the existing forward
    candidates and, when it fits, input-only F4. Each candidate is sample-checked
    and measured as a complete operation; no full DBWD is timed or executed.

    Tuning overwrites the supplied outputs; it does not preserve their previous
    values. Call flex_conv_13 afterwards to obtain the selected plan's result.
    Inputs are never overwritten. Sampling is a tuning filter, not a substitute
    for the network's full numerical correctness/gradient checks.
    """
    inputs = (x_fwd, weight_fwd, bias_fwd, x_dbwd, weight_dbwd, ggI, ggW, gO, ggb)
    outputs = (out_o, out_ggO, out_gI, out_gW)
    workload = describe_flex_conv_13(
        *inputs, out_o=out_o, out_ggO=out_ggO, out_gI=out_gI, out_gW=out_gW,
        stride=stride, padding=padding, dilation=dilation, precision=precision,
        fwd_precision=fwd_precision, workspace_mb=workspace_mb,
        fwd_workspace_mb=fwd_workspace_mb, fwd_algorithm=fwd_algorithm,
        dbwd_algorithm=dbwd_algorithm)
    baseline = _default_serial(workload)
    if not tune:
        return baseline
    if (isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1
            or isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1):
        raise ValueError("rounds and iterations must be positive integers")
    with torch.cuda.device(x_dbwd.device):
        output = _execute_into(inputs, outputs, baseline)
        # Clone the samples before any candidate writes the same destinations.
        reference = tuple(None if t is None else _sample(t).float().clone() for t in output)
        del output
        candidates = [baseline]
        for candidate in _candidates(inputs, baseline):
            try:
                output = _execute_into(inputs, outputs, candidate)
                if _matches(output, reference):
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
            for index in order:
                samples[index].append(_event_ms_into(inputs, outputs, candidates[index], iterations))
    times = [median(values) for values in samples]
    serial = min((index for index, candidate in enumerate(candidates)
                  if candidate.execution == "serial"), key=times.__getitem__)
    wins = [index for index, candidate in enumerate(candidates)
            if candidate.execution == "fused"
            and all(a < b for a, b in zip(samples[index], samples[serial]))]
    selected = min(wins, key=times.__getitem__) if wins else serial
    return replace(candidates[selected], serial_ms=times[serial], selected_ms=times[selected])
