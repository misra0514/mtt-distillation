"""Group-first FP32 forward candidates with bounded temporary storage."""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

WINOGRAD = "winograd2"
PACKED = "packed_bmm_stream"
WINOGRAD4 = "winograd4"
PHASE = "phase_stride2"
CHANNELS_LAST = "torch_channels_last"
WORKSPACE_ALGORITHMS = (WINOGRAD, PACKED, WINOGRAD4, PHASE)
OPTIMIZED_ALGORITHMS = WORKSPACE_ALGORITHMS + (CHANNELS_LAST,)


@dataclass(frozen=True)
class WorkspacePlan:
    groups_per_chunk: int
    positions_per_chunk: int
    positions_per_group: int
    transform_planes: int
    workspace_bytes: int


def workspace_plan(dims, algorithm, workspace_mb):
    """Temporary tensors only. Does not include the final output/library scratch."""
    g, b, c, o, _, _, r, s, p, q = dims
    if algorithm not in WORKSPACE_ALGORITHMS:
        raise ValueError(f"Unsupported workspace planner algorithm: {algorithm}")
    if not math.isfinite(workspace_mb) or workspace_mb <= 0:
        raise ValueError("workspace_mb must be positive and finite")
    # Keep flattened block indices in int32 even if a very large cap is requested.
    cap = int(min(workspace_mb, 8191) * 2**20)
    if algorithm == PHASE:
        return phase_plan(dims, cap)
    winograd = algorithm in (WINOGRAD, WINOGRAD4)
    tile = 4 if algorithm == WINOGRAD4 else 2 if winograd else 1
    planes = (tile + 2) ** 2 if winograd else 1
    total = b * triton.cdiv(p, tile) * triton.cdiv(q, tile)
    weights = planes * o * c * 4 if winograd else 0
    per_position = 4 * planes * ((c if winograd else c * r * s) + o)
    groups = min(g, max(1, cap // (weights + total * per_position)))
    positions = min(total, (cap // groups - weights) // per_position)
    if positions < 1:
        raise ValueError(f"workspace_mb too small for one {algorithm} tile")
    # Use a regular, aligned primary chunk. Keep a compact last chunk.
    if positions < total and positions >= 256:
        positions = (positions // 128) * 128
    return WorkspacePlan(groups, positions, total, planes,
                         groups * (weights + positions * per_position))


def winograd_supported(r, s, sh, sw, dh, dw):
    return (r, s, sh, sw, dh, dw) == (3, 3, 1, 1, 1, 1)


def phase_supported(r, s, sh, sw, dh, dw):
    return r == s and r in (3, 7) and (sh, sw, dh, dw) == (2, 2, 1, 1)


@triton.jit
def _pack_columns(X, Columns, start,
                  B: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                  R: tl.constexpr, S: tl.constexpr, P: tl.constexpr, Q: tl.constexpr,
                  SH: tl.constexpr, SW: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
                  DH: tl.constexpr, DW: tl.constexpr, N: tl.constexpr,
                  BK: tl.constexpr, BN: tl.constexpr):
    g = tl.program_id(1).to(tl.int64)
    tiles_n: tl.constexpr = tl.cdiv(N, BN)
    pid = tl.program_id(0)
    k = (pid // tiles_n) * BK + tl.arange(0, BK)
    n = (pid % tiles_n) * BN + tl.arange(0, BN)
    pos = start + n
    ih = ((pos // Q) % P)[None, :] * SH - PH + ((k // S) % R)[:, None] * DH
    iw = (pos % Q)[None, :] * SW - PW + (k % S)[:, None] * DW
    c = (k // (R * S))[:, None]
    x_base = ((g * B + (pos // (P * Q))[None, :]) * C + c) * H * W
    active = (k[:, None] < C * R * S) & (n[None, :] < N)
    valid = active & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
    data = tl.load(X + x_base + ih * W + iw, valid, other=0.0)
    tl.store(Columns + (g * C * R * S + k[:, None]) * N + n[None, :], data, active)


@triton.jit
def _store_product(Product, Bias, Y, start,
                   B: tl.constexpr, O: tl.constexpr, SP: tl.constexpr,
                   N: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr):
    g = tl.program_id(1).to(tl.int64)
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = ix < O * N
    o = ix // N
    pos = start + ix % N
    value = tl.load(Product + g * O * N + ix, active, other=0.0)
    if HAS_BIAS:
        value += tl.load(Bias + g * O + o, active, other=0.0)
    out = ((g * B + pos // SP) * O + o) * SP + pos % SP
    tl.store(Y + out, value, active)


@triton.jit
def _weight_axis(x0, x1, x2):
    return x0, 0.5 * (x0 + x1 + x2), 0.5 * (x0 - x1 + x2), x2


@triton.jit
def _input_axis(x0, x1, x2, x3):
    return x0 - x2, x1 + x2, x2 - x1, x1 - x3


@triton.jit
def _output_axis(x0, x1, x2, x3):
    return x0 + x1 + x2, x1 - x2 - x3


@triton.jit
def _store_four(ptr, stride: tl.constexpr, mask, v0, v1, v2, v3):
    tl.store(ptr, v0, mask)
    tl.store(ptr + stride, v1, mask)
    tl.store(ptr + 2 * stride, v2, mask)
    tl.store(ptr + 3 * stride, v3, mask)


@triton.jit
def _weight_row(ptr, active):
    w0 = tl.load(ptr, active, other=0.0)
    w1 = tl.load(ptr + 1, active, other=0.0)
    w2 = tl.load(ptr + 2, active, other=0.0)
    return _weight_axis(w0, w1, w2)


@triton.jit
def _transform_weight(Weight, U, C: tl.constexpr, O: tl.constexpr, BLOCK: tl.constexpr):
    g = tl.program_id(1).to(tl.int64)
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = ix < O * C
    ptr = Weight + (g * O * C + ix) * 9
    a0, a1, a2, a3 = _weight_row(ptr, active)
    b0, b1, b2, b3 = _weight_row(ptr + 3, active)
    c0, c1, c2, c3 = _weight_row(ptr + 6, active)
    dst = U + g * 16 * O * C + ix
    u0, u1, u2, u3 = _weight_axis(a0, b0, c0)
    _store_four(dst, 4 * O * C, active, u0, u1, u2, u3)
    u0, u1, u2, u3 = _weight_axis(a1, b1, c1)
    _store_four(dst + O * C, 4 * O * C, active, u0, u1, u2, u3)
    u0, u1, u2, u3 = _weight_axis(a2, b2, c2)
    _store_four(dst + 2 * O * C, 4 * O * C, active, u0, u1, u2, u3)
    u0, u1, u2, u3 = _weight_axis(a3, b3, c3)
    _store_four(dst + 3 * O * C, 4 * O * C, active, u0, u1, u2, u3)


@triton.jit
def _input_row(ptr, ih, iw, active, H: tl.constexpr, W: tl.constexpr):
    valid_h = active & (ih >= 0) & (ih < H)
    row = ptr + ih * W + iw
    d0 = tl.load(row, valid_h & (iw >= 0) & (iw < W), other=0.0)
    d1 = tl.load(row + 1, valid_h & (iw + 1 >= 0) & (iw + 1 < W), other=0.0)
    d2 = tl.load(row + 2, valid_h & (iw + 2 >= 0) & (iw + 2 < W), other=0.0)
    d3 = tl.load(row + 3, valid_h & (iw + 3 >= 0) & (iw + 3 < W), other=0.0)
    return _input_axis(d0, d1, d2, d3)


@triton.jit
def _transform_input(X, V, start,
                     B: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                     TP: tl.constexpr, TQ: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
                     N: tl.constexpr, BLOCK: tl.constexpr):
    g = tl.program_id(1).to(tl.int64)
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = ix < C * N
    tile = start + ix % N
    ptr = X + ((g * B + tile // (TP * TQ)) * C + ix // N) * H * W
    ih = 2 * (tile // TQ % TP) - PH
    iw = 2 * (tile % TQ) - PW
    a0, a1, a2, a3 = _input_row(ptr, ih, iw, active, H, W)
    b0, b1, b2, b3 = _input_row(ptr, ih + 1, iw, active, H, W)
    c0, c1, c2, c3 = _input_row(ptr, ih + 2, iw, active, H, W)
    d0, d1, d2, d3 = _input_row(ptr, ih + 3, iw, active, H, W)
    dst = V + g * 16 * C * N + ix
    v0, v1, v2, v3 = _input_axis(a0, b0, c0, d0)
    _store_four(dst, 4 * C * N, active, v0, v1, v2, v3)
    v0, v1, v2, v3 = _input_axis(a1, b1, c1, d1)
    _store_four(dst + C * N, 4 * C * N, active, v0, v1, v2, v3)
    v0, v1, v2, v3 = _input_axis(a2, b2, c2, d2)
    _store_four(dst + 2 * C * N, 4 * C * N, active, v0, v1, v2, v3)
    v0, v1, v2, v3 = _input_axis(a3, b3, c3, d3)
    _store_four(dst + 3 * C * N, 4 * C * N, active, v0, v1, v2, v3)


@triton.jit
def _product_row(ptr, active, gap: tl.constexpr):
    m0 = tl.load(ptr, active, other=0.0)
    m1 = tl.load(ptr + gap, active, other=0.0)
    m2 = tl.load(ptr + 2 * gap, active, other=0.0)
    m3 = tl.load(ptr + 3 * gap, active, other=0.0)
    return _output_axis(m0, m1, m2, m3)


@triton.jit
def _transform_output(Product, Bias, Y, start,
                      B: tl.constexpr, O: tl.constexpr, P: tl.constexpr, Q: tl.constexpr,
                      TP: tl.constexpr, TQ: tl.constexpr, N: tl.constexpr,
                      HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr):
    g = tl.program_id(1).to(tl.int64)
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = ix < O * N
    ptr = Product + g * 16 * O * N + ix
    a0, a1 = _product_row(ptr, active, O * N)
    b0, b1 = _product_row(ptr + 4 * O * N, active, O * N)
    c0, c1 = _product_row(ptr + 8 * O * N, active, O * N)
    d0, d1 = _product_row(ptr + 12 * O * N, active, O * N)
    y00, y10 = _output_axis(a0, b0, c0, d0)
    y01, y11 = _output_axis(a1, b1, c1, d1)
    if HAS_BIAS:
        bias = tl.load(Bias + g * O + ix // N, active, other=0.0)
        y00 += bias
        y01 += bias
        y10 += bias
        y11 += bias
    tile = start + ix % N
    p = 2 * (tile // TQ % TP)
    q = 2 * (tile % TQ)
    dst = Y + ((g * B + tile // (TP * TQ)) * O + ix // N) * P * Q + p * Q + q
    tl.store(dst, y00, active)
    tl.store(dst + 1, y01, active & (q + 1 < Q))
    tl.store(dst + Q, y10, active & (p + 1 < P))
    tl.store(dst + Q + 1, y11, active & (p + 1 < P) & (q + 1 < Q))


# Winograd F(4,3) transforms.


@triton.jit
def _weight_axis4(a, b, c):
    return (a * 0.25, -(a + b + c) * (1.0 / 6), (b - a - c) * (1.0 / 6),
            (a + 2 * b + 4 * c) * (1.0 / 24), (a - 2 * b + 4 * c) * (1.0 / 24), c)


@triton.jit
def _input_axis4(a, b, c, d, e, f):
    middle = e - 4 * c
    cross = d - 4 * b
    outer = e - c
    twice = 2 * (d - b)
    return 4 * a - 5 * c + e, middle + cross, middle - cross, outer + twice, outer - twice, 4 * b - 5 * d + f


@triton.jit
def _output_axis4(a, b, c, d, e, f):
    b_plus_c = b + c
    b_minus_c = b - c
    d_plus_e = d + e
    d_minus_e = d - e
    return a + b_plus_c + d_plus_e, b_minus_c + 2 * d_minus_e, b_plus_c + 4 * d_plus_e, b_minus_c + 8 * d_minus_e + f


@triton.jit
def _weight_row4(ptr, active):
    return _weight_axis4(tl.load(ptr, active, 0.0),
                        tl.load(ptr + 1, active, 0.0),
                        tl.load(ptr + 2, active, 0.0))


@triton.jit
def _input_row4(ptr, y, x, active, H: tl.constexpr, W: tl.constexpr):
    row = ptr + y * W + x
    valid = active & (y >= 0) & (y < H)
    a = _load_pixel(row, x, valid, W, 0)
    b = _load_pixel(row, x, valid, W, 1)
    c = _load_pixel(row, x, valid, W, 2)
    d = _load_pixel(row, x, valid, W, 3)
    e = _load_pixel(row, x, valid, W, 4)
    f = _load_pixel(row, x, valid, W, 5)
    return _input_axis4(a, b, c, d, e, f)


@triton.jit
def _load_pixel(row, x, valid, W: tl.constexpr, OFFSET: tl.constexpr):
    return tl.load(row + OFFSET, valid & (x + OFFSET >= 0) & (x + OFFSET < W), 0.0)


@triton.jit
def _store_six(ptr, stride: tl.constexpr, active, a, b, c, d, e, f):
    tl.store(ptr, a, active)
    tl.store(ptr + stride, b, active)
    tl.store(ptr + 2 * stride, c, active)
    tl.store(ptr + 3 * stride, d, active)
    tl.store(ptr + 4 * stride, e, active)
    tl.store(ptr + 5 * stride, f, active)


@triton.jit
def _store_weight_column(ptr, step: tl.constexpr, active, a, b, c):
    v0, v1, v2, v3, v4, v5 = _weight_axis4(a, b, c)
    _store_six(ptr, 6 * step, active, v0, v1, v2, v3, v4, v5)


@triton.jit
def _store_input_column(ptr, step: tl.constexpr, active, a, b, c, d, e, f):
    v0, v1, v2, v3, v4, v5 = _input_axis4(a, b, c, d, e, f)
    _store_six(ptr, 6 * step, active, v0, v1, v2, v3, v4, v5)


@triton.jit
def transform_weight4(Weight, U, C: tl.constexpr, O: tl.constexpr, BLOCK: tl.constexpr):
    g = tl.program_id(1).to(tl.int64)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = index < O * C
    ptr = Weight + (g * O * C + index) * 9
    a0, a1, a2, a3, a4, a5 = _weight_row4(ptr, active)
    b0, b1, b2, b3, b4, b5 = _weight_row4(ptr + 3, active)
    c0, c1, c2, c3, c4, c5 = _weight_row4(ptr + 6, active)
    dst = U + g * 36 * O * C + index
    step: tl.constexpr = O * C
    _store_weight_column(dst, step, active, a0, b0, c0)
    _store_weight_column(dst + step, step, active, a1, b1, c1)
    _store_weight_column(dst + 2 * step, step, active, a2, b2, c2)
    _store_weight_column(dst + 3 * step, step, active, a3, b3, c3)
    _store_weight_column(dst + 4 * step, step, active, a4, b4, c4)
    _store_weight_column(dst + 5 * step, step, active, a5, b5, c5)


@triton.jit
def transform_input4(X, V, start, B: tl.constexpr, C: tl.constexpr,
                     H: tl.constexpr, W: tl.constexpr, TP: tl.constexpr, TQ: tl.constexpr,
                     PH: tl.constexpr, PW: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    g = tl.program_id(1).to(tl.int64)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = index < C * N
    tile = start + index % N
    ptr = X + ((g * B + tile // (TP * TQ)) * C + index // N) * H * W
    y = 4 * (tile // TQ % TP) - PH
    x = 4 * (tile % TQ) - PW
    a0, a1, a2, a3, a4, a5 = _input_row4(ptr, y, x, active, H, W)
    b0, b1, b2, b3, b4, b5 = _input_row4(ptr, y + 1, x, active, H, W)
    c0, c1, c2, c3, c4, c5 = _input_row4(ptr, y + 2, x, active, H, W)
    d0, d1, d2, d3, d4, d5 = _input_row4(ptr, y + 3, x, active, H, W)
    e0, e1, e2, e3, e4, e5 = _input_row4(ptr, y + 4, x, active, H, W)
    f0, f1, f2, f3, f4, f5 = _input_row4(ptr, y + 5, x, active, H, W)
    dst = V + g * 36 * C * N + index
    step: tl.constexpr = C * N
    _store_input_column(dst, step, active, a0, b0, c0, d0, e0, f0)
    _store_input_column(dst + step, step, active, a1, b1, c1, d1, e1, f1)
    _store_input_column(dst + 2 * step, step, active, a2, b2, c2, d2, e2, f2)
    _store_input_column(dst + 3 * step, step, active, a3, b3, c3, d3, e3, f3)
    _store_input_column(dst + 4 * step, step, active, a4, b4, c4, d4, e4, f4)
    _store_input_column(dst + 5 * step, step, active, a5, b5, c5, d5, e5, f5)


@triton.jit
def _product_row4(ptr, active, GAP: tl.constexpr):
    a = tl.load(ptr, active, 0.0)
    b = tl.load(ptr + GAP, active, 0.0)
    c = tl.load(ptr + 2 * GAP, active, 0.0)
    d = tl.load(ptr + 3 * GAP, active, 0.0)
    e = tl.load(ptr + 4 * GAP, active, 0.0)
    f = tl.load(ptr + 5 * GAP, active, 0.0)
    return _output_axis4(a, b, c, d, e, f)


@triton.jit
def _store_output_column(dst, bias, active, p, P: tl.constexpr, Q: tl.constexpr, a, b, c, d, e, f):
    y0, y1, y2, y3 = _output_axis4(a, b, c, d, e, f)
    tl.store(dst, y0 + bias, active)
    tl.store(dst + Q, y1 + bias, active & (p + 1 < P))
    tl.store(dst + 2 * Q, y2 + bias, active & (p + 2 < P))
    tl.store(dst + 3 * Q, y3 + bias, active & (p + 3 < P))


@triton.jit
def transform_output4(Product, Bias, Y, start, B: tl.constexpr, O: tl.constexpr,
                      P: tl.constexpr, Q: tl.constexpr, TP: tl.constexpr, TQ: tl.constexpr,
                      N: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr):
    g = tl.program_id(1).to(tl.int64)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = index < O * N
    oc = index // N
    tile = start + index % N
    p = 4 * (tile // TQ % TP)
    q = 4 * (tile % TQ)
    ptr = Product + g * 36 * O * N + index
    a0, a1, a2, a3 = _product_row4(ptr, active, O * N)
    b0, b1, b2, b3 = _product_row4(ptr + 6 * O * N, active, O * N)
    c0, c1, c2, c3 = _product_row4(ptr + 12 * O * N, active, O * N)
    d0, d1, d2, d3 = _product_row4(ptr + 18 * O * N, active, O * N)
    e0, e1, e2, e3 = _product_row4(ptr + 24 * O * N, active, O * N)
    f0, f1, f2, f3 = _product_row4(ptr + 30 * O * N, active, O * N)
    if HAS_BIAS:
        bias = tl.load(Bias + g * O + oc, active, 0.0)
    else:
        bias = 0.0
    dst = Y + ((g * B + tile // (TP * TQ)) * O + oc) * P * Q + p * Q + q
    _store_output_column(dst, bias, active, p, P, Q, a0, b0, c0, d0, e0, f0)
    _store_output_column(dst + 1, bias, active & (q + 1 < Q), p, P, Q, a1, b1, c1, d1, e1, f1)
    _store_output_column(dst + 2, bias, active & (q + 2 < Q), p, P, Q, a2, b2, c2, d2, e2, f2)
    _store_output_column(dst + 3, bias, active & (q + 3 < Q), p, P, Q, a3, b3, c3, d3, e3, f3)


# Stride-two parity packing and channels-last Torch.


@dataclass(frozen=True)
class PhaseWorkspacePlan:
    groups_per_chunk: int
    images_per_group_chunk: int
    packed_height: int
    packed_width: int
    workspace_bytes: int


def phase_plan(dims, cap):
    groups, batch, channels, _, _, _, r, s, p, q = dims
    height = p + (r - 1) // 2
    width = q + (s - 1) // 2
    per_image = 4 * channels * height * width * 4
    images = min(batch, cap // per_image)
    if images < 1:
        raise ValueError("workspace_mb too small to pack one image for phase_stride2")
    group_chunk = min(groups, cap // (images * per_image))
    return PhaseWorkspacePlan(group_chunk, images, height, width,
                              group_chunk * images * per_image)


@triton.jit
def _pack_phases(X, Packed, first_group, first_image,
                 B: tl.constexpr, IMAGES: tl.constexpr, C: tl.constexpr,
                 H: tl.constexpr, W: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
                 HP: tl.constexpr, WP: tl.constexpr, BLOCK: tl.constexpr):
    local_group = tl.program_id(1).to(tl.int64)
    group = first_group + local_group
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    image = index // (4 * C * HP * WP)
    phase = (index // (C * HP * WP)) % 4
    channel = (index // (HP * WP)) % C
    y = 2 * (index // WP % HP) + phase // 2 - PH
    x = 2 * (index % WP) + phase % 2 - PW
    active = image < IMAGES
    src = ((group * B + first_image + image) * C + channel) * H * W + y * W + x
    value = tl.load(X + src, active & (y >= 0) & (y < H) & (x >= 0) & (x < W), 0.0)
    tl.store(Packed + local_group * IMAGES * 4 * C * HP * WP + index, value, active)


@triton.jit
def _phase_conv(Packed, Weight, Bias, Y, first_group, first_image,
                B: tl.constexpr, IMAGES: tl.constexpr, C: tl.constexpr, O: tl.constexpr,
                R: tl.constexpr, S: tl.constexpr, P: tl.constexpr, Q: tl.constexpr,
                HP: tl.constexpr, WP: tl.constexpr, HAS_BIAS: tl.constexpr,
                TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr):
    local_group = tl.program_id(1).to(tl.int64)
    group = first_group + local_group
    pid = tl.program_id(0)
    mtiles: tl.constexpr = (O + TM - 1) // TM
    ntiles: tl.constexpr = (IMAGES * P * Q + TN - 1) // TN
    # Keep nearby CTAs on the same input tile for reuse across output channels.
    first_m = pid // (4 * ntiles) * 4
    width_m = tl.minimum(mtiles - first_m, 4)
    local_pid = pid % (4 * ntiles)
    oc = (first_m + local_pid % width_m) * TM + tl.arange(0, TM)
    n = (local_pid // width_m) * TN + tl.arange(0, TN)
    image = n // (P * Q)
    p = n // Q % P
    q = n % Q
    k0 = tl.arange(0, TK)
    ksize: tl.constexpr = C * R * S
    in_base = (local_group * IMAGES + image) * 4 * C * HP * WP
    w_base = (group * O + oc) * ksize
    acc = tl.zeros((TM, TN), tl.float32)
    for step in range(tl.cdiv(ksize, TK)):
        k = step * TK + k0
        c = k // (R * S)
        r = k // S % R
        s = k % S
        phase = (r % 2) * 2 + s % 2
        lane = ((phase * C + c) * HP + r // 2) * WP + s // 2
        a = tl.load(Weight + w_base[:, None] + k[None, :],
                    (oc[:, None] < O) & (k[None, :] < ksize), 0.0)
        x = tl.load(Packed + lane[:, None] + (in_base + p * WP + q)[None, :],
                    (k[:, None] < ksize) & (n[None, :] < IMAGES * P * Q), 0.0)
        acc = tl.dot(a, x, acc, input_precision="ieee")
    if HAS_BIAS:
        acc += tl.load(Bias + group * O + oc, oc < O, 0.0)[:, None]
    out = ((group * B + first_image + image[None, :]) * O + oc[:, None]) * P * Q
    tl.store(Y + out + (n % (P * Q))[None, :], acc,
             (oc[:, None] < O) & (n[None, :] < IMAGES * P * Q))


def phase_forward(x, weight, bias, dims, spatial, plan):
    g, b, c, o, h, w, r, s, p, q = dims
    _, _, ph, pw, _, _ = spatial
    hp, wp = plan.packed_height, plan.packed_width
    y = x.new_empty((g * b, o, p, q))
    tm, tn, tk = 32, (64 if p * q >= 64 else 32), 32
    for first_group in range(0, g, plan.groups_per_chunk):
        groups = min(g - first_group, plan.groups_per_chunk)
        for first_image in range(0, b, plan.images_per_group_chunk):
            images = min(b - first_image, plan.images_per_group_chunk)
            packed = x.new_empty((groups, images, 4, c, hp, wp))
            _pack_phases[(triton.cdiv(images * 4 * c * hp * wp, 256), groups)](
                x, packed, first_group, first_image, b, images, c, h, w, ph, pw, hp, wp, 256,
            )
            _phase_conv[(triton.cdiv(o, tm) * triton.cdiv(images * p * q, tn), groups)](
                packed, weight, weight if bias is None else bias, y, first_group, first_image,
                b, images, c, o, r, s, p, q, hp, wp, bias is not None, tm, tn, tk,
                num_warps=4, num_stages=3,
            )
            del packed
    return y


def torch_channels_last_forward(x, weight, bias, dims, spatial):
    g, b, c, o, h, w, r, s, p, q = dims
    sh, sw, ph, pw, dh, dw = spatial
    # Materialize the Torch input directly in physical NHWC order.
    native = x.view(g, b, c, h, w).permute(1, 3, 4, 0, 2).contiguous()
    native = native.view(b, h, w, g * c).permute(0, 3, 1, 2)
    # Reorder the current weights inside the call, including the cost in timing.
    kernel = weight.view(g * o, c, r, s).permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
    y = F.conv2d(native, kernel, None if bias is None else bias.view(g * o),
                 (sh, sw), (ph, pw), (dh, dw), groups=g)
    del native, kernel
    return y.view(b, g, o, p, q).transpose(0, 1).contiguous().view(g * b, o, p, q)


# Grouped launch helpers.


def _packed_chunk(x, weight, bias, y, dims, spatial, positions, chunk):
    g, b, c, o, h, w, r, s, p, q = dims
    k = c * r * s
    for start in range(0, positions, chunk):
        n = min(chunk, positions - start)
        columns = x.new_empty((g, k, n))
        product = x.new_empty((g, o, n))
        grid = (triton.cdiv(k, 16) * triton.cdiv(n, 64), g)
        _pack_columns[grid](x, columns, start, b, c, h, w, r, s, p, q, *spatial, n, 16, 64)
        torch.bmm(weight.view(g, o, k), columns, out=product)
        _store_product[(triton.cdiv(o * n, 256), g)](
            product, weight if bias is None else bias, y, start, b, o, p * q, n,
            bias is not None, 256,
        )
        del columns, product


def _winograd_chunk(x, weight, bias, y, dims, spatial, positions, chunk, tile):
    g, b, c, o, h, w, _, _, p, q = dims
    _, _, ph, pw, _, _ = spatial
    tp, tq = triton.cdiv(p, tile), triton.cdiv(q, tile)
    planes = (tile + 2) ** 2
    if tile == 4:
        weight_kernel, input_kernel, output_kernel = transform_weight4, transform_input4, transform_output4
        block = 64
    else:
        weight_kernel, input_kernel, output_kernel = _transform_weight, _transform_input, _transform_output
        block = 128
    transformed_weight = x.new_empty((g * planes, o, c))
    weight_kernel[(triton.cdiv(o * c, block), g)](weight, transformed_weight, c, o, block)
    for start in range(0, positions, chunk):
        n = min(chunk, positions - start)
        transformed_input = x.new_empty((g * planes, c, n))
        product = x.new_empty((g * planes, o, n))
        input_kernel[(triton.cdiv(c * n, block), g)](
            x, transformed_input, start, b, c, h, w, tp, tq, ph, pw, n, block,
        )
        torch.bmm(transformed_weight, transformed_input, out=product)
        output_kernel[(triton.cdiv(o * n, block), g)](
            product, weight if bias is None else bias, y, start, b, o, p, q, tp, tq,
            n, bias is not None, block,
        )
        del transformed_input, product


def optimized_forward(x, weight, bias, dims, spatial, algorithm, workspace_mb):
    geometry = (*dims[6:8], *spatial[:2], *spatial[4:])
    if algorithm == PHASE:
        if not phase_supported(*geometry):
            raise ValueError("phase_stride2 requires 3x3 or 7x7, stride=2, dilation=1")
        plan = workspace_plan(dims, algorithm, workspace_mb)
        with torch.cuda.device(x.device):
            return phase_forward(x, weight, bias, dims, spatial, plan)
    if algorithm == CHANNELS_LAST:
        if torch.backends.cudnn.allow_tf32:
            raise ValueError("torch_channels_last requires cuDNN TF32 disabled")
        return torch_channels_last_forward(x, weight, bias, dims, spatial)
    if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != "highest":
        raise ValueError("FP32 BMM requires matmul precision highest and TF32 disabled")
    if algorithm in (WINOGRAD, WINOGRAD4) and not winograd_supported(*geometry):
        raise ValueError("Winograd requires 3x3, stride=1, dilation=1")
    plan = workspace_plan(dims, algorithm, workspace_mb)
    g, b, _, o, _, _, _, _, p, q = dims
    with torch.cuda.device(x.device):
        y = x.new_empty((g * b, o, p, q))
        for first in range(0, g, plan.groups_per_chunk):
            end = min(g, first + plan.groups_per_chunk)
            lo, hi = first * b, end * b
            args = (x[lo:hi], weight[first:end], None if bias is None else bias[first:end],
                    y[lo:hi], (end - first, *dims[1:]), spatial,
                    plan.positions_per_group, plan.positions_per_chunk)
            if algorithm == PACKED:
                _packed_chunk(*args)
            else:
                _winograd_chunk(*args, tile=4 if algorithm == WINOGRAD4 else 2)
    return y
