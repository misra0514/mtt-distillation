"""Preallocated Stage2+4 convolution outputs, using the existing BWD backend.

``flex_conv24`` is a separate direct-call API. It does not replace, wrap by
monkeypatch, or modify ``grouped_conv_bwd.conv_bwd``. The existing selectors,
workspace planners, Triton kernels and BMM launchers are shared. Only the
small host drivers which own the final output allocations are reproduced
here with explicit destinations.

Inputs are contiguous group-first FP32 CUDA tensors. With all three outputs
supplied, native providers write those buffers directly. The measured Torch
providers retain their original ATen computations and copy/unpack their
returned tensors directly to the supplied outputs. ``describe_route`` reports
that distinction. Temporary algorithm workspaces are still per-call.

Optional input_group_range and weight_group_range select the dX and dW/dB
consumers independently. Only those contractions are launched. Group slices
are contiguous views; skipped output regions retain their existing contents.
Full-output calls retain the original launch sequence and workspace plan.

The final old-cohort correction is deliberately outside this API: there is
no ``add_dx`` or ``v_fuse`` argument, and all backend launchers receive no add.
"""
from __future__ import annotations

import torch
import triton
import operator
import math

from . import grouped_conv_bwd as _bwd

__all__ = ["flex_conv24", "describe_route"]


_SMALL_DIRECT = {
    "v12_direct16": ("implicit16", (32, 32, 16, 4)),
    "v12_bmm_dx": ("bmm", (32, 32, 16, 4)),
    "v17_direct16_bk32": ("implicit16_bk32", (32, 32, 32, 4)),
    "v17_chunk32": ("chunk32", (32, 32, 16, 4)),
    "v17_chunk16_bk32": ("chunk16", (32, 32, 32, 4)),
    "v19_group_bmm_dx_bk32": ("group_bmm", (32, 32, 32, 4)),
    "v26_small_bmm_dx_bk32": ("bmm", (32, 32, 32, 4)),
}
_RGB_CHUNKED = {
    "v14_rgb_chunk32": (32, 16, False),
    "v14_rgb_chunk64": (64, 16, False),
    "v15_rgb64_double": (64, 16, True),
    "v15_rgb64_bk32": (64, 32, False),
    "v15_rgb32_bk32": (32, 32, False),
}
_JOINT_VARIANTS = {
    "v18_joint_flat128": (False, False, False, False),
    "v18_allg": (True, False, False, False),
    "v20_balanced_f4": (False, True, False, False),
    "v26_joint_compact": (False, False, True, False),
    "v26_joint_compact_dxbmm": (False, False, True, True),
}
_LEGACY_ALGORITHMS = frozenset({
    "torch_group_first", "torch_g1", "v7_f2", "v9_f4dw", "v11_joint_bmm",
    "v13_rgb_implicit", "v13_rgb_bmm", "v17_rgb64k32", "v17_rgb128k32",
    "v16_s2_mixed64", "v16_pointwise_mixed64", "v26_rgb_bmm_dx",
    "v20_joint_direct", "v20_split_direct",
    *_SMALL_DIRECT, *_RGB_CHUNKED, *_JOINT_VARIANTS,
    "v21_bmm_dx", "v21_fused_dw", "v21_bmm_dx_fused_dw",
    "v22_row_dw", "v23_f4_bmm_dw",
})


def _legacy_route(algorithm, geometry, dx_schedule=None):
    if algorithm not in _LEGACY_ALGORITHMS:
        raise ValueError(f"unsupported flex_conv24 algorithm {algorithm!r}; "
                         "the separate output driver must match the installed backend")
    return dict(kind="legacy", algorithm=algorithm, geometry=geometry,
                precision=None, dx_schedule=dx_schedule, dw_schedule=None,
                io_mode="torch_return_copy" if algorithm in ("torch_group_first", "torch_g1")
                else "direct_out")


def _resolve_tiled(x, weight, d, geometry, groups, algorithm, precision,
                   dx_schedule, dw_schedule, large_batch_tc, measured_auto):
    """The backend's _run_tiled selection order, before output allocation."""
    shape = _bwd._validate_general(x, weight, d, *geometry, groups)
    if precision != "ieee" and (torch.version.hip is not None or
                                 _bwd._tiled_device(x.device)[0] < 8):
        raise ValueError("Tensor Core mode requires an NVIDIA GPU with SM80 or newer")
    schedules_default = dx_schedule is None and dw_schedule is None
    if measured_auto and algorithm == "auto" and schedules_default and large_batch_tc is not False:
        measured = _bwd._measured_tc_algorithm(x, shape, geometry)
        if measured == "v11_joint_bmm":
            return _legacy_route(measured, geometry)
        if measured is not None:
            algorithm = measured
    if algorithm == "torch_stem7":
        _, _, c, _, _, _, _, _, r, s = shape
        if ((c, r, s, *geometry) != (3, 7, 7, (2, 2), (3, 3), (1, 1))
                or not schedules_default or not torch.backends.cudnn.enabled):
            raise ValueError("torch_stem7 requires RGB 7x7/s2/p3/d1 with cuDNN enabled and default schedules")
        return dict(kind="torch_stem7", algorithm=algorithm, geometry=geometry,
                    precision=precision, dx_schedule=None, dw_schedule=None,
                    io_mode="torch_return_copy")
    explicit_f4 = algorithm in ("winograd_f4_large_batch", "winograd_f4_equal_channels")
    auto_f4 = (large_batch_tc is None or large_batch_tc) and algorithm == "auto" and schedules_default
    if explicit_f4 or auto_f4:
        plan = _bwd._large_batch_f4_plan(
            shape, geometry, precision, expanded=algorithm == "winograd_f4_equal_channels")
        if plan is not None and schedules_default:
            return dict(kind="large_f4", algorithm=algorithm if explicit_f4 else "winograd_f4_large_batch",
                        geometry=geometry, precision=precision, dx_schedule=None,
                        dw_schedule=None, plan=plan, io_mode="direct_out")
        if explicit_f4:
            raise ValueError(f"{algorithm} requires eligible 3x3/s1/p1 equal-channel inputs "
                             "with TF32x3, workspace, and the default dX/dW schedule")
    if algorithm == "auto":
        algorithm, dx_schedule, dw_schedule = _bwd._tiled_auto_options(
            x, shape, geometry, precision, dx_schedule, dw_schedule)
    algorithm = _bwd._tiled_algorithm(shape, geometry, algorithm)
    if algorithm == "winograd_f4" and precision == "tf32":
        raise ValueError("winograd_f4 requires tf32x3 or ieee to limit transform-domain error")
    plan = _bwd._tiled_plan(x, weight, d, shape, geometry, algorithm,
                          dx_schedule=dx_schedule, dw_schedule=dw_schedule)
    return dict(kind="tiled", algorithm=algorithm, geometry=geometry,
                precision=precision, dx_schedule=dx_schedule, dw_schedule=dw_schedule,
                plan=plan, io_mode="direct_out")


def _resolve_route(x, weight, d, stride, padding, dilation, groups, *,
                   algorithm, dx_schedule, tensor_core, precision,
                   dw_schedule, large_batch_tc):
    geometry = _bwd._pair(stride), _bwd._pair(padding), _bwd._pair(dilation)
    if tensor_core or precision is not None or algorithm in _bwd._TILED_ALGORITHMS or dw_schedule is not None:
        mode = _bwd._tiled_precision(tensor_core, precision)
        return _resolve_tiled(x, weight, d, geometry, groups, algorithm, mode,
                              dx_schedule, dw_schedule, large_batch_tc,
                              tensor_core and precision is None)
    if dx_schedule is not None:
        if dx_schedule not in ("width_f4", "stream4") or algorithm not in (
                "v21_bmm_dx", "v21_bmm_dx_fused_dw", "v23_f4_bmm_dw"):
            raise ValueError("dx_schedule requires an explicit small-B BMM-dX control and width_f4 or stream4")
    if algorithm in ("auto", "custom_auto"):
        g, b, c, h, w = x.shape
        _, o, _, r, s = weight.shape
        _, _, _, p, q = d.shape
        metadata = (g, b, c, o, h, w, p, q, r, s, *geometry)
        algorithm = (_bwd._select_auto_algorithm(x, weight, d, metadata)
                     if algorithm == "auto" else _bwd._select_algorithm_metadata(*metadata))
        if algorithm == "implicit":
            return _resolve_tiled(x, weight, d, geometry, groups, "implicit", "ieee",
                                  None, None, None, False)
    return _legacy_route(algorithm, geometry, dx_schedule)


def _group_range(value, total, name):
    if value is None:
        return 0, total
    try:
        first, last = value
        first, last = operator.index(first), operator.index(last)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a (first, last) pair of group indices") from None
    if not 0 <= first <= last <= total:
        raise ValueError(f"{name} must satisfy 0 <= first <= last <= G")
    return first, last


def describe_route(x, weight, grad_output, stride=1, padding=1, dilation=1,
                   groups=1, *, algorithm="auto", dx_schedule=None,
                   tensor_core=False, precision=None, dw_schedule=None,
                   large_batch_tc=None, input_group_range=None, weight_group_range=None):
    """Describe the actual selected path; allocate no tensor outputs/workspace.

    ``precision`` is the tiled mode, or None for a legacy provider (whose
    BMM operations retain the caller's PyTorch precision settings). The
    selector observes the caller's grad mode, exactly as the original API.
    ``workspace_upper_bound_bytes`` is None for unplanned legacy paths; for
    tiled dX-only calls it is the required live algorithm scratch, excluding
    inputs/outputs. Other planned calls report the complete-plan upper bound.
    """
    route = _resolve_route(x, weight, grad_output, stride, padding, dilation, groups,
                           algorithm=algorithm, dx_schedule=dx_schedule,
                           tensor_core=tensor_core, precision=precision,
                           dw_schedule=dw_schedule, large_batch_tc=large_batch_tc)
    info = {key: route[key] for key in
            ("algorithm", "io_mode", "precision", "dx_schedule", "dw_schedule")}
    info.update(input_group_range=_group_range(input_group_range, x.shape[0], "input_group_range"),
                weight_group_range=_group_range(weight_group_range, x.shape[0], "weight_group_range"))
    # Conv13 may reuse the dX-only route under a smaller caller workspace
    # budget. Report this phase's live scratch, without allocating it.
    plan = route.get("plan")
    upper_bound = None if plan is None else plan.get("workspace_bytes")
    dx_first, dx_last = info["input_group_range"]
    dw_first, dw_last = info["weight_group_range"]
    if dx_first == dx_last and dw_first == dw_last:
        upper_bound = 0
    elif dw_first == dw_last and route["kind"] == "tiled":
        if route["algorithm"] == "winograd_f4":
            f4 = plan["f4"]
            active = min(dx_last - dx_first, f4["groups"])
            c, o, tiles = x.shape[2], weight.shape[1], f4["tiles"]
            upper_bound = active * 36 * ((c + o) * tiles + c * o) * 4
        else:
            shape = plan["dx_workspace"]
            upper_bound = 0 if shape is None else (
                min(dx_last - dx_first, shape[0]) * math.prod(shape[1:]) * 4)
    info["workspace_upper_bound_bytes"] = upper_bound
    return info


def _validate_outputs(x, weight, d, dx, dw, db, geometry, groups,
                      input_group_range=None, weight_group_range=None):
    g, _, _, o, *_ = _bwd._validate_general(x, weight, d, *geometry, groups)
    inputs = (("x", x), ("weight", weight), ("grad_output", d))
    outputs = (("out_grad_input", dx, tuple(x.shape)),
               ("out_grad_weight", dw, tuple(weight.shape)),
               ("out_grad_bias", db, (g, o)))
    for name, tensor in inputs:
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous group-first storage")
    live_outputs = []
    for name, tensor, shape in outputs:
        optional = (name == "out_grad_bias" or
                    (name == "out_grad_input" and input_group_range is not None
                     and input_group_range[0] == input_group_range[1]) or
                    (name == "out_grad_weight" and weight_group_range is not None
                     and weight_group_range[0] == weight_group_range[1]))
        if tensor is None and optional:
            continue
        if (not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape
                or tensor.device != x.device or tensor.dtype != x.dtype):
            raise ValueError(f"{name} must have shape {shape} and match input device/dtype")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if tensor.requires_grad:
            raise ValueError(f"{name} must not require gradients for this manual into API")
        live_outputs.append((name, tensor))
    # Contiguous byte intervals include each view's own storage offset. Thus
    # disjoint slices of one arena are accepted without depending on _base.
    def interval(tensor):
        first = tensor.data_ptr()
        return first, first + tensor.numel() * tensor.element_size()
    for index, (name, tensor) in enumerate(live_outputs):
        first, last = interval(tensor)
        for other_name, other in (*inputs, *live_outputs[:index]):
            lo, hi = interval(other)
            if first < hi and lo < last:
                raise ValueError(f"{name} overlaps {other_name}")


def _run_standard(x, weight, d, dx, dw, db, geometry, groups, algorithm,
                  need_dx=True, need_dw=True):
    _bwd._validate(x, weight, d, *geometry, groups)
    with torch.cuda.device(x.device):
        x, weight, d = (t.contiguous() for t in (x, weight, d))
        if algorithm == "v11_joint_bmm":
            if not (need_dx and need_dw):
                _run_f4_single(x, weight, d, dx, dw, db,
                               _bwd.joint_f4_plan(x, d), need_dx, dw_bmm=True)
                return
            work = _bwd.joint_f4_workspace(x, d)
            _bwd.launch_joint_f4(x, weight, d, dx, dw, db, work,
                                 dw_gemm=_bwd.launch_f4_gemm_bmm, dx_add=None)
            return
        if need_dx:
            gx_work = _bwd.grad_x_workspace(d, dx)
            _bwd.launch_grad_x(d, weight, dx, gx_work, dx_add=None)
            del gx_work
        if not need_dw:
            return
        if algorithm == "v9_f4dw":
            gw_work = _bwd.grad_weight_f4_workspace(x, d)
            _bwd.launch_grad_weight_bias_f4(x, d, dw, db, gw_work)
        else:
            gw_work = _bwd.grad_weight_workspace(x, d)
            _bwd.launch_grad_weight_bias(x, d, dw, db, gw_work, _bwd.launch_winograd_gemm_v7)


def _run_small(x, weight, d, dx, dw, db, geometry, groups, algorithm,
               need_dx=True, need_dw=True):
    _bwd._validate(x, weight, d, *geometry, groups)
    kind, dw_schedule = _SMALL_DIRECT[algorithm]
    with torch.cuda.device(x.device):
        x, weight, d = (t.contiguous() for t in (x, weight, d))
        if not need_dx:
            pass
        elif kind in ("implicit16", "implicit16_bk32"):
            _bwd.launch_grad_x_implicit(d, weight, dx, 16, 32,
                                        32 if kind == "implicit16_bk32" else 16, 4, dx_add=None)
        elif kind in ("chunk32", "chunk16"):
            workspace = _bwd.grad_x_batch_chunk_workspace(x)
            _bwd.launch_grad_x_batch_chunked(d, weight, dx, workspace,
                                             32 if kind == "chunk32" else 16, 64, 16, 4, dx_add=None)
        elif kind == "bmm":
            workspace = _bwd.grad_x_workspace(d, dx)
            _bwd.launch_grad_x_bmm(d, weight, dx, workspace, dx_add=None)
        else:
            workspace = _bwd.grad_x_group_bmm_workspace(x)
            _bwd.launch_grad_x_group_bmm(d, weight, dx, workspace, dx_add=None)
        if need_dw:
            _bwd.launch_grad_weight_bias_direct(x, d, dw, db, *dw_schedule)


def _run_rgb(x, weight, d, dx, dw, db, geometry, groups, algorithm,
             need_dx=True, need_dw=True):
    _, b, c, _, _, _ = _bwd._validate(x, weight, d, *geometry, groups)
    if c != 3:
        raise ValueError("RGB candidates require C=3")
    with torch.cuda.device(x.device):
        x, weight, d = (t.contiguous() for t in (x, weight, d))
        if algorithm in ("v13_rgb_implicit", "v13_rgb_bmm"):
            if not need_dx:
                pass
            elif algorithm == "v13_rgb_implicit":
                _bwd.launch_grad_x_implicit(d, weight, dx, 16, 16, 16, 4, dx_add=None)
            else:
                workspace = _bwd.grad_x_workspace(d, dx)
                _bwd.launch_grad_x_bmm(d, weight, dx, workspace, dx_add=None)
            if need_dw:
                _bwd.launch_rgb_grad_weight_bias(x, d, dw, db, None)
            return
        if algorithm in ("v17_rgb64k32", "v17_rgb128k32"):
            block_n, dw_bm = (64, 32) if algorithm == "v17_rgb64k32" else (128, 64)
            if need_dx:
                _bwd.launch_rgb_grad_x_direct3(d, weight, dx, block_n, 32,
                                                8 if block_n >= 128 else 4, dx_add=None)
            if need_dw:
                _bwd.launch_rgb_grad_weight_bias(x, d, dw, db, None, dw_bm, 32)
            return
        group_bmm = algorithm == "v26_rgb_bmm_dx"
        if group_bmm:
            g, _, _, h, w = x.shape
            o = d.shape[2]
            current = _bwd._select_algorithm_metadata(g, b, 3, o, h, w, h, w,
                                                     3, 3, (1, 1), (1, 1), (1, 1))
            bm = 32 if current in ("v13_rgb_implicit", "v17_rgb64k32",
                                   "v14_rgb_chunk32", "v15_rgb32_bk32") else 64
            bk = 32 if current in ("v17_rgb64k32", "v15_rgb32_bk32", "v15_rgb64_bk32") else 16
            doubled = current == "v15_rgb64_double"
        else:
            bm, bk, doubled = _RGB_CHUNKED[algorithm]
        split = _bwd._scaled_rgb_split(x, d, bm, 2) if doubled else None
        if not need_dx:
            pass
        elif group_bmm and b == 1:
            gx_work = _bwd.grad_x_workspace(d, dx)
            _bwd.launch_grad_x_bmm(d, weight, dx, gx_work, dx_add=None)
        elif group_bmm:
            gx_work = _bwd.grad_x_group_bmm_workspace(x)
            _bwd.launch_grad_x_group_bmm(d, weight, dx, gx_work, dx_add=None)
        else:
            gx_work = _bwd.grad_x_batch_chunk_workspace(x)
            _bwd.launch_grad_x_batch_chunked(d, weight, dx, gx_work, dx_add=None)
        if need_dx:
            del gx_work
        if need_dw:
            _bwd.launch_rgb_grad_weight_bias(x, d, dw, db, split, bm=bm, bk=bk)


def _run_joint(x, weight, d, dx, dw, db, geometry, groups, algorithm,
               need_dx=True, need_dw=True):
    _bwd._validate(x, weight, d, *geometry, groups)
    all_groups, balanced, compact_tail, dx_bmm = _JOINT_VARIANTS[algorithm]
    with torch.cuda.device(x.device):
        x, weight, d = (t.contiguous() for t in (x, weight, d))
        plan = _bwd.balanced_f4_plan(x, d, _bwd.WORKSPACE_LIMIT_BYTES) if balanced else None
        if not (need_dx and need_dw):
            if plan is None:
                plan = (_bwd.joint_f4_plan_grouped(x, d, groups=x.shape[0]) if all_groups
                        else _bwd.joint_f4_plan(x, d))
            _run_f4_single(x, weight, d, dx, dw, db, plan, need_dx,
                           dx_bmm=dx_bmm, dw_bmm=True, compact_tail=compact_tail)
            return
        work = _bwd.joint_f4_workspace_flat(x, d, _bwd.WORKSPACE_LIMIT_BYTES,
                                            x.shape[0] if all_groups else None, plan=plan)
        _bwd.launch_joint_f4(x, weight, d, dx, dw, db, work,
                             dx_gemm=_bwd.launch_f4_dx_gemm_bmm if dx_bmm else None,
                             dw_gemm=_bwd.launch_f4_gemm_bmm,
                             compact_tail=compact_tail, dx_add=None)


def _run_v20(x, weight, d, dx, dw, db, geometry, groups, algorithm,
             need_dx=True, need_dw=True):
    _bwd._validate(x, weight, d, *geometry, groups)
    joint = algorithm == "v20_joint_direct" and need_dx and need_dw
    with torch.cuda.device(x.device):
        x, weight, d = (t.contiguous() for t in (x, weight, d))
        if need_dx and not joint:
            _bwd.launch_grad_x_implicit(d, weight, dx, 16, 32, 32, 4, dx_add=None)
        if need_dw:
            _bwd.launch_v20_direct(x, weight, d, dx if dx is not None else dw,
                                  dw, db, joint, dx_add=None)


def _run_v21(x, weight, d, dx, dw, db, geometry, groups, algorithm, dx_schedule,
             need_dx=True, need_dw=True):
    _bwd._validate(x, weight, d, *geometry, groups)
    tile = _bwd.v21_tile_size(x)
    if algorithm == "v23_f4_bmm_dw" and tile != 4:
        raise ValueError("v23_f4_bmm_dw requires the small F(4,3) family (8 < max(H,W) <= 16)")
    with torch.cuda.device(x.device):
        x, weight, d = (t.contiguous() for t in (x, weight, d))
        if not need_dx:
            pass
        elif dx_schedule == "width_f4":
            _bwd._launch_width_f4(d, weight, dx,
                                   _bwd._width_f4_workspace(d, dx, _bwd.WORKSPACE_LIMIT_BYTES),
                                   dx_add=None)
        else:
            cols = _bwd.grad_x_workspace(d[:4], dx[:4]) if dx_schedule == "stream4" else _bwd.grad_x_workspace(d, dx)
            dx_fn = _bwd.launch_grad_x if algorithm == "v21_fused_dw" else _bwd.launch_grad_x_bmm
            dx_fn(d, weight, dx, cols, dx_add=None)
            del cols
        if not need_dw:
            return
        if algorithm == "v22_row_dw":
            work = _bwd.v22_dw_workspace(x, d)
            _bwd.launch_v22_weight_bias(x, d, dw, db, work)
        elif algorithm in ("v21_fused_dw", "v21_bmm_dx_fused_dw"):
            work = _bwd.v21_dw_workspace(x, d)
            _bwd.launch_v21_weight_bias(x, d, dw, db, work)
        elif tile == 2:
            work = _bwd.grad_weight_workspace(x, d)
            _bwd.launch_grad_weight_bias(x, d, dw, db, work, _bwd.launch_winograd_gemm_v7)
        else:
            work = _bwd.grad_weight_f4_workspace(x, d)
            gemm = _bwd.launch_f4_gemm_bmm if algorithm == "v23_f4_bmm_dw" else _bwd.launch_f4_gemm
            _bwd.launch_grad_weight_bias_f4(x, d, dw, db, work, gemm)


def _run_resnet_s2(x, weight, d, dx, dw, db, geometry, groups,
                   need_dx=True, need_dw=True):
    _, _, _, _, _, _, _, _, r, s = _bwd._validate_general(x, weight, d, *geometry, groups)
    expected_pad = 1 if r == 3 else 0
    if (r != s or r not in (1, 3) or geometry != ((2, 2), (expected_pad, expected_pad), (1, 1))):
        raise ValueError("v16 ResNet family requires 3x3/s2/p1 or 1x1/s2/p0")
    with torch.cuda.device(x.device):
        x, weight, d = (t.contiguous() for t in (x, weight, d))
        if not need_dx:
            pass
        elif r == 3:
            _bwd.launch_s2_grad_x_parity(d, weight, dx, 32, 64, 16, 4, dx_add=None)
        else:
            _bwd.launch_pointwise_s2_grad_x(d, weight, dx, 32, 64, 16, 4, dx_add=None)
        if need_dw:
            _bwd.launch_direct_grad_weight(x, d, dw, None, 64, 32, 16)
            _bwd.launch_grad_bias(d, db)


def _run_f4_single(x, weight, d, dx, dw, db, plan, need_dx, *,
                   dx_bmm=False, dw_bmm=False, compact_tail=False, precision=None):
    """One live F4 phase, retaining its transforms and contraction precision."""
    g, b, c, h, w = x.shape
    o = weight.shape[1]
    gc, tc = min(g, plan["groups"]), plan["tiles"]
    total = b * triton.cdiv(h, 4) * triton.cdiv(w, 4)
    if need_dx:
        packed = x.new_empty((gc, 36, o, tc))
        other = x.new_empty((gc, 36, c, tc))
        product = x.new_empty((gc, 36, c, o))
    else:
        packed = x.new_empty((gc, 36, c, tc))
        other = x.new_empty((gc, 36, o, tc))
        product = x.new_empty((gc, 36, o, c))
    full, tail = (packed, other), (packed, other)
    if compact_tail:
        tail_width = min(tc, triton.cdiv(total % tc, 16) * 16)
        if 0 < tail_width < tc:
            tail = tuple(t.view(-1)[:t.numel() // tc * tail_width]
                         .view(*t.shape[:-1], tail_width) for t in full)
    for first in range(0, g, gc):
        last = min(first + gc, g)
        active = last - first
        xp, dp = x[first:last], d[first:last]
        if need_dx:
            _bwd.launch_f4_pack_weight_dx(weight[first:last], product)
        for start in range(0, total, tc):
            vp, op = tail if total - start < tc else full
            width = vp.shape[-1]
            if need_dx:
                # No A*dY*A^T transform or dW contraction is needed here.
                _bwd.launch_f4_pack_x(dp, vp, start)
                if precision is not None:
                    bn = 16 if width <= 16 else 32 if width <= 32 else 64
                    _bwd.launch_f4_dx_gemm_schedule(product, vp, op, active, c, o,
                                                   32, bn, 32, 4, precision=precision)
                elif dx_bmm:
                    _bwd.launch_f4_dx_gemm_bmm(product, vp, op, active, c, o)
                else:
                    _bwd.launch_f4_dx_gemm(product, vp, op, active, c, o)
                _bwd.launch_f4_dx_output(op, dx[first:last], start, add_args=_bwd._NO_DX_ADD)
            else:
                # No weight transform, dX contraction or dX inverse is run.
                _bwd.launch_f4_pack_x(xp, vp, start)
                _bwd.launch_f4_pack_d(dp, op, start)
                if precision is not None:
                    _bwd.launch_f4_gemm_schedule(vp, op, product, active, c, o,
                                                start != 0, 32, 32 if c < 64 else 64,
                                                16 if width <= 16 else 32, 4,
                                                precision=precision)
                elif dw_bmm:
                    _bwd.launch_f4_gemm_bmm(vp, op, product, active, c, o, start != 0)
                else:
                    _bwd.launch_f4_gemm_explicit(vp, op, product, active, c, o, start != 0)
        if not need_dx:
            _bwd.launch_f4_inverse(product, dw[first:last])
    if not need_dx:
        _bwd.launch_grad_bias(d, db)


def _run_torch(x, weight, d, dx, dw, db, geometry, algorithm,
               need_dx=True, need_dw=True):
    g, b, c = x.shape[:3]
    o = weight.shape[1]
    if algorithm == "torch_stem7":
        x, weight, d = (t.contiguous() for t in (x, weight, d))
        for group in range(g):
            gx, gw, gb = torch.ops.aten.convolution_backward.default(
                d[group], x[group], weight[group], [o], *geometry,
                False, (0, 0), 1, (need_dx, need_dw, need_dw))
            if need_dx:
                dx[group].copy_(gx)
            if need_dw:
                dw[group].copy_(gw)
                db[group].copy_(gb)
            del gx, gw, gb
        return
    groups_per_call = 1 if algorithm == "torch_g1" else g
    for first in range(0, g, groups_per_call):
        last = min(g, first + groups_per_call)
        part = slice(first, last)
        active = last - first
        if not (need_dx and need_dw):
            dp = _bwd._pack_torch_activation(d[part])
            if need_dx:
                # conv2d_input needs the input shape, not an activation pack.
                wp = weight[part].flatten(0, 1).contiguous()
                gx = torch.nn.grad.conv2d_input((b, active * c, *x.shape[-2:]),
                                                wp, dp, *geometry, active)
                dx[part].copy_(gx.reshape(b, active, c, *gx.shape[-2:]).transpose(0, 1))
                del wp, gx
            else:
                xp = _bwd._pack_torch_activation(x[part])
                gw = torch.nn.grad.conv2d_weight(xp, (active * o, *weight.shape[2:]),
                                                 dp, *geometry, active)
                dw[part].copy_(gw.reshape_as(weight[part]))
                db[part].copy_(dp.sum(dim=(0, 2, 3)).reshape(active, o))
                del xp, gw
            del dp
            continue
        xp, wp, dp = _bwd._prepare_torch_native(x[part], weight[part], d[part])
        gx, gw, gb = _bwd._torch_conv_bwd(xp, wp, dp, *geometry, active)
        del xp, wp, dp
        # Direct unpack to final destinations: no contiguous group-first
        # intermediate and no second copy of the complete results.
        dx[part].copy_(gx.reshape(b, active, c, *gx.shape[-2:]).transpose(0, 1))
        dw[part].copy_(gw.reshape_as(weight[part]))
        db[part].copy_(gb.reshape(active, o))
        del gx, gw, gb


def _run_tiled(x, weight, d, dx, dw, db, route, need_dx=True, need_dw=True):
    plan, precision = route["plan"], route["precision"]
    with torch.cuda.device(x.device):
        x, weight, d = (t.contiguous() for t in (x, weight, d))
        if route["algorithm"] == "winograd_f4":
            if not (need_dx and need_dw):
                _run_f4_single(x, weight, d, dx, dw, db, plan["f4"], need_dx,
                               compact_tail=True, precision=precision)
                return
            workspace = _bwd.joint_f4_workspace_flat(x, d, plan=plan["f4"])
            _bwd._launch_tiled_f4(x, weight, d, dx, dw, db, workspace, precision, dx_add=None)
        else:
            if need_dx:
                workspace = x.new_empty(plan["dx_workspace"]) if plan["dx_workspace"] else None
                _bwd._launch_tiled_dx(d, weight, dx, workspace, plan, precision, dx_add=None)
                del workspace
            if need_dw:
                workspace = x.new_empty(plan["dw_workspace"]) if plan["dw_workspace"] else None
                packed_x_shape = plan["packed_x_workspace"]
                packed_x = x.new_empty(packed_x_shape) if packed_x_shape else None
                _bwd._launch_tiled_dw_full(x, d, dw, db, workspace, plan, precision, packed_x=packed_x)


def _run_large_f4(x, weight, d, dx, dw, db, plan, need_dx=True, need_dw=True):
    """Original streamed F4 host loop with caller-owned final outputs."""
    x, weight, d = (t.contiguous() for t in (x, weight, d))
    g, b, c, h, w = x.shape
    o = weight.shape[1]
    groups, capacity = plan["groups"], plan["tiles"]
    split, total, streamed = plan["split_k"], plan["total_tiles"], plan["streamed"]
    spatial_merge = plan["spatial_merge"]
    e = x.new_empty((groups, 36, o, capacity)) if need_dw else None
    shared = x.new_empty((groups, 36, c, capacity))
    m = x.new_empty((groups, 36, c, capacity)) if need_dx else None
    u = x.new_empty((groups, 36, c, o)) if need_dx else None
    sums = x.new_empty((groups, split, 36, o, c)) if need_dw else None
    if not need_dw:
        correction = None
    elif spatial_merge:
        correction = x.new_empty((groups, o, c, 3, 3))
    else:
        correction = torch.empty_like(sums) if streamed else sums
    for first in range(0, g, groups):
        part = slice(first, first + groups)
        xp, dp = x[part], d[part]
        dxp = dx[part] if need_dx else None
        dwp, dbp = (dw[part], db[part]) if need_dw else (None, None)
        active = xp.shape[0]
        if need_dx:
            _bwd.launch_f4_pack_weight_dx(weight[part], u)
        for start in range(0, total, capacity):
            width = min(capacity, triton.cdiv(total - start, 32) * 32)
            if width == capacity:
                ep, vp, mp = e, shared, m
            else:
                ep, vp, mp = (t.view(-1)[:active * 36 * c * width]
                              .view(active, 36, c, width) if t is not None else None
                              for t in (e, shared, m))
            if need_dx and need_dw:
                _bwd.launch_f4_joint_pack_d(dp, vp, ep, start)
            elif need_dx:
                _bwd.launch_f4_pack_x(dp, vp, start)
            else:
                _bwd.launch_f4_pack_d(dp, ep, start)
            if need_dw:
                _bwd._wg_f4_bias_chunk[(o, active)](
                    ep, dbp, o, width, start != 0, triton.next_power_of_2(width), num_warps=4)
            if need_dx:
                _bwd.launch_f4_dx_gemm_schedule(u, vp, mp, active, c, o, 64, 64, 32, 4,
                                               precision="tf32x3")
                _bwd.launch_f4_dx_output(mp, dxp, start, add_args=_bwd._NO_DX_ADD)
            if not need_dw:
                continue
            _bwd.launch_f4_pack_x(xp, vp, start)
            add = start != 0
            _bwd._wg_f4_gemm[(triton.cdiv(o, 32) * triton.cdiv(c, 64), active, 36 * split)](
                vp, ep, sums, c, o, width, add and not spatial_merge, 32, 64, 32, "tf32x3",
                split, correction, streamed and not spatial_merge, num_warps=4, num_stages=2,
                enable_fp_fusion=False)
            if spatial_merge or start + width >= total:
                if split > 1:
                    _bwd._wg_f4_reduce_splits[(triton.cdiv(36 * o * c, 256), active)](
                        sums, 36 * o * c, split, 256, num_warps=4)
                _bwd._wg_f4_inverse[(triton.cdiv(active * o * c, 64),)](
                    sums, dwp, active, c, o, 64, split, correction, spatial_merge,
                    add, num_warps=4)


def _execute_route(x, weight, d, dx, dw, db, route, groups,
                    need_dx=True, need_dw=True):
    geometry, algorithm = route["geometry"], route["algorithm"]
    if route["kind"] == "tiled":
        _run_tiled(x, weight, d, dx, dw, db, route, need_dx, need_dw)
    elif route["kind"] == "large_f4":
        with torch.cuda.device(x.device):
            _run_large_f4(x, weight, d, dx, dw, db, route["plan"], need_dx, need_dw)
    elif route["io_mode"] == "torch_return_copy":
        _bwd._validate_general(x, weight, d, *geometry, groups)
        with torch.cuda.device(x.device):
            _run_torch(x, weight, d, dx, dw, db, geometry, algorithm, need_dx, need_dw)
    elif algorithm in ("v7_f2", "v9_f4dw", "v11_joint_bmm"):
        _run_standard(x, weight, d, dx, dw, db, geometry, groups, algorithm, need_dx, need_dw)
    elif algorithm in _SMALL_DIRECT:
        _run_small(x, weight, d, dx, dw, db, geometry, groups, algorithm, need_dx, need_dw)
    elif algorithm in _JOINT_VARIANTS:
        _run_joint(x, weight, d, dx, dw, db, geometry, groups, algorithm, need_dx, need_dw)
    elif algorithm in ("v20_joint_direct", "v20_split_direct"):
        _run_v20(x, weight, d, dx, dw, db, geometry, groups, algorithm, need_dx, need_dw)
    elif algorithm in _bwd._V21_ALGORITHMS:
        _run_v21(x, weight, d, dx, dw, db, geometry, groups, algorithm,
                  route["dx_schedule"], need_dx, need_dw)
    elif algorithm in ("v16_s2_mixed64", "v16_pointwise_mixed64"):
        _run_resnet_s2(x, weight, d, dx, dw, db, geometry, groups, need_dx, need_dw)
    else:
        _run_rgb(x, weight, d, dx, dw, db, geometry, groups, algorithm, need_dx, need_dw)


def _restricted_route(route, active_groups):
    """Keep the selected algorithm/tiles; shrink only group-shaped storage."""
    if route["kind"] == "tiled":
        plan = route["plan"]
        if plan["shape"][0] == active_groups:
            return route
        plan = dict(plan, shape=(active_groups, *plan["shape"][1:]))
        for name in ("dx_workspace", "dw_workspace", "packed_x_workspace"):
            shape = plan.get(name)
            if shape is not None:
                plan[name] = (min(active_groups, shape[0]), *shape[1:])
        if "f4" in plan:
            f4 = plan["f4"]
            count = min(active_groups, f4["groups"])
            plan["f4"] = dict(f4, groups=count, bytes=f4["bytes"] // f4["groups"] * count)
        return dict(route, plan=plan)
    if route["kind"] == "large_f4":
        plan = route["plan"]
        count = min(active_groups, plan["groups"])
        return dict(route, plan=dict(plan, groups=count,
                                     workspace_bytes=plan["workspace_bytes"] // plan["groups"] * count))
    return route


def _run_selected_groups(x, weight, d, dx, dw, db, route, dx_range, dw_range):
    """Launch contractions only for groups whose results have consumers."""
    # Sharing F4 transforms is still useful in the overlap. Separate providers
    # already split dX/dW, so keep their dX as one full-range launch family.
    joint = (route["kind"] == "large_f4" or route["algorithm"] == "winograd_f4"
             or route["algorithm"] in _JOINT_VARIANTS
             or route["algorithm"] in ("v11_joint_bmm", "v20_joint_direct"))
    if joint or dx_range == dw_range:
        endpoints = sorted(set((*dx_range, *dw_range)))
        work = []
        for first, last in zip(endpoints, endpoints[1:]):
            need_dx = dx_range[0] <= first < dx_range[1]
            need_dw = dw_range[0] <= first < dw_range[1]
            if need_dx or need_dw:
                work.append((first, last, need_dx, need_dw))
    else:
        work = []
        if dx_range[0] < dx_range[1]:
            work.append((*dx_range, True, False))
        if dw_range[0] < dw_range[1]:
            work.append((*dw_range, False, True))
    for first, last, need_dx, need_dw in work:
        part = slice(first, last)
        active = last - first
        _execute_route(x[part], weight[part], d[part],
                        dx[part] if need_dx else None,
                        dw[part] if need_dw else None,
                        db[part] if need_dw else None,
                        _restricted_route(route, active), active, need_dx, need_dw)


def flex_conv24(x, weight, grad_output, stride=1, padding=1, dilation=1,
                groups=1, *, out_grad_input, out_grad_weight, out_grad_bias=None,
                algorithm="auto", dx_schedule=None, tensor_core=False,
                precision=None, dw_schedule=None, large_batch_tc=None, validate=True,
                input_group_range=None, weight_group_range=None):
    """Write requested Conv BWD group ranges into preallocated outputs.

    Shapes: x/dx [G,B,C,H,W], weight/dw [G,O,C,R,S], grad_output
    [G,B,O,P,Q], db [G,O]. By default every output element is overwritten.
    input_group_range=(first,last) restricts dX; weight_group_range restricts
    both dW and dB. Ranges are closed-open group intervals, with None meaning
    all groups. Elements outside a range are untouched, and their reductions
    are not launched. Empty ranges skip a whole phase and permit its output
    pointer to be None. Bias omission uses scratch only when dW/dB is active.
    Disjoint contiguous views of a larger allocation are supported.

    Geometry, algorithm and precision options retain the backend semantics.
    validate=False skips only the extra destination/alias/contiguity checks;
    it does not disable the selected backend's geometry/precision validation.
    Selection observes the caller's grad mode; the actual manual writes run
    under no_grad. Returns None. Add the Stage4 correction separately.
    """
    dx_range = _group_range(input_group_range, x.shape[0], "input_group_range")
    dw_range = _group_range(weight_group_range, x.shape[0], "weight_group_range")
    route = _resolve_route(x, weight, grad_output, stride, padding, dilation, groups,
                           algorithm=algorithm, dx_schedule=dx_schedule,
                           tensor_core=tensor_core, precision=precision,
                           dw_schedule=dw_schedule, large_batch_tc=large_batch_tc)
    with torch.no_grad():
        geometry = route["geometry"]
        if validate:
            _validate_outputs(x, weight, grad_output, out_grad_input,
                              out_grad_weight, out_grad_bias, geometry, groups,
                              dx_range, dw_range)
        dx, dw = out_grad_input, out_grad_weight
        db = out_grad_bias
        if db is None and dw_range[0] < dw_range[1]:
            db = x.new_empty((x.shape[0], weight.shape[1]))
        if dx_range == dw_range == (0, x.shape[0]):
            _execute_route(x, weight, grad_output, dx, dw, db, route, groups)
        else:
            # Validate the complete geometry even for an empty pair of ranges.
            _bwd._validate_general(x, weight, grad_output, *geometry, groups)
            _run_selected_groups(x, weight, grad_output, dx, dw, db, route, dx_range, dw_range)
