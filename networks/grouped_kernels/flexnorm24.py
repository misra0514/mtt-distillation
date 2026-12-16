"""Stage 2+4 InstanceNorm + ReLU backward and AvgPool backward.

The optional add_dx applies the old cohort correction during the dX store.
Both stages use the same FP32 statistics, validation helpers and KernelConfig.
"""
import math
import torch
import triton
import triton.language as tl

if __package__:
    from .flexnorm13 import (
        KernelConfig, _norm_stats, _check, _vec, _act_shape, _check_out,
        _config, _interval, _intersects, _binding_key,
    )
else:
    from flexnorm13 import (
        KernelConfig, _norm_stats, _check, _vec, _act_shape, _check_out,
        _config, _interval, _intersects, _binding_key,
    )


@triton.jit
def _sum2(a, b, c, d):
    return a+c, b+d


@triton.jit
def _norm_bwd_rows(X, W, RELU, DY, ADD, DX, PART_W, PART_B, DW, DB,
                   F: tl.constexpr, B: tl.constexpr, C: tl.constexpr,
                   M: tl.constexpr, EPS: tl.constexpr,
                   R: tl.constexpr, S: tl.constexpr, TILES: tl.constexpr,
                   HAS_DB: tl.constexpr, HAS_ADD: tl.constexpr,
                   ADD_START: tl.constexpr, ADD_GROUPS: tl.constexpr,
                   SHIFTED: tl.constexpr,
                   INTERLEAVE: tl.constexpr):
    pid = tl.program_id(0)
    if INTERLEAVE:
        g, tile = pid % F, pid // F
    else:
        g, tile = pid // TILES, pid % TILES
    r = tile*R+tl.arange(0, R)
    valid_row = r < B*C
    c = r % C
    row = g.to(tl.int64)*B*C+r.to(tl.int64)
    base = row*M
    col = tl.arange(0, S)
    valid = valid_row[:, None] & (col[None, :] < M)
    z, inv = _norm_stats(X, base, col, valid_row, M, EPS, SHIFTED)
    off = base[:, None]+col[None, :]
    gate = tl.load(RELU+off, valid, other=0.) > 0.
    d = tl.where(gate, tl.load(DY+off, valid, other=0.), 0.)
    sd, sdz = tl.reduce((d, d*z), 1, _sum2)
    affine = g.to(tl.int64)*C+c
    gamma = tl.load(W+affine, valid_row, other=0.)
    dx = (d-sd[:, None]/M-z*(sdz[:, None]/M))*(gamma*inv)[:, None]
    if HAS_ADD:
        old_group = g-ADD_START
        old_base = (old_group.to(tl.int64)*B*C+r.to(tl.int64))*M
        add_valid = valid & (old_group >= 0) & (old_group < ADD_GROUPS)
        dx += tl.load(ADD+old_base[:, None]+col[None, :], add_valid, other=0.)
    tl.store(DX+off, dx, valid)
    if B == 1:
        tl.store(DW+affine, sdz, valid_row)
        if HAS_DB:
            tl.store(DB+affine, sd, valid_row)
    else:
        tl.store(PART_W+row, sdz, valid_row)
        if HAS_DB:
            tl.store(PART_B+row, sd, valid_row)


@triton.jit
def _norm_bwd_affine(PART_W, PART_B, DW, DB,
                     B: tl.constexpr, C: tl.constexpr,
                     BC: tl.constexpr, BB: tl.constexpr, HAS_DB: tl.constexpr):
    g = tl.program_id(0)
    c = tl.program_id(1)*BC+tl.arange(0, BC)
    # Iterate over batch chunks to bound the register footprint at large IPC.
    # Reducing spatial sums has already happened in _norm_bwd_rows.
    b = tl.arange(0, BB)
    acc_w = tl.full((BB, BC), 0., tl.float32)
    if HAS_DB:
        acc_b = tl.full((BB, BC), 0., tl.float32)
    for start in range(0, tl.cdiv(B, BB)):
        row = start*BB+b
        off = (g.to(tl.int64)*B+row[:, None].to(tl.int64))*C+c[None, :]
        valid = (row[:, None] < B) & (c[None, :] < C)
        acc_w += tl.load(PART_W+off, valid, other=0.)
        if HAS_DB:
            acc_b += tl.load(PART_B+off, valid, other=0.)
    affine = g.to(tl.int64)*C+c
    if HAS_DB:
        total_w, total_b = tl.reduce((acc_w, acc_b), 0, _sum2)
        tl.store(DW+affine, total_w, c < C)
        tl.store(DB+affine, total_b, c < C)
    else:
        tl.store(DW+affine, tl.sum(acc_w, 0), c < C)


def _validate_norm_bwd(tensors, Fuse, eps, config, partial_weight, partial_bias,
                       add_dx_group_start=0):
    x, weight, relu, dy, dx, dw, db, add_dx = tensors
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        raise ValueError('primal_x must be a CUDA tensor')
    _check(x, x.device, 'primal_x', required=True)
    if not isinstance(Fuse, int) or isinstance(Fuse, bool) or Fuse <= 0:
        raise ValueError('Fuse must be a positive integer')
    b, c, height, width, _ = _act_shape(x, Fuse)
    m = height*width
    if min(b, c, height, width) <= 0 or m <= 1:
        raise ValueError('positive dimensions and H*W > 1 required')
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError('eps must be finite and positive')
    _check(weight, x.device, 'weight', required=True)
    _vec(weight, Fuse, c, x.device, 'weight')
    for name, tensor in (('primal_relu', relu), ('grad_output', dy)):
        _check_out(tensor, x.shape, x.device, name)
    _check_out(dx, x.shape, x.device, 'out_grad_input')
    _check_out(dw, weight.shape, x.device, 'out_grad_weight')
    if db is not None:
        _vec(db, Fuse, c, x.device, 'out_grad_bias')
    if not isinstance(add_dx_group_start, int) or isinstance(add_dx_group_start, bool):
        raise ValueError('add_dx_group_start must be an integer')
    add_count = 0
    if add_dx is not None:
        _check(add_dx, x.device, 'add_dx', required=True)
        if add_dx.ndim == 4:
            add_count = add_dx.shape[0]//b
            expected = (add_count*b, c, height, width)
        elif add_dx.ndim == 5:
            add_count = add_dx.shape[0]
            expected = (add_count, b, c, height, width)
        else:
            raise ValueError('add_dx must contain compact groups in FF rank 4 or 5')
        if add_count < 1 or tuple(add_dx.shape) != expected:
            raise ValueError('add_dx must have the same per-group geometry as primal_x')
    elif add_dx_group_start != 0:
        raise ValueError('add_dx_group_start is unused when add_dx is None')
    if add_dx_group_start < 0 or add_dx_group_start+add_count > Fuse:
        raise ValueError('add_dx cohort falls outside the physical model groups')
    cfg = _config(config, m)
    for name, partial in (('partial_weight', partial_weight), ('partial_bias', partial_bias)):
        if partial is not None:
            _check_out(partial, (Fuse, b, c), x.device, name)
    if db is None and partial_bias is not None:
        raise ValueError('partial_bias is unused when out_grad_bias is None')
    outputs = [('out_grad_input', dx), ('out_grad_weight', dw), ('out_grad_bias', db)]
    if b > 1:
        outputs.extend((('partial_weight', partial_weight), ('partial_bias', partial_bias)))
    used = []
    inputs = [_interval(t) for t in (x, weight, relu, dy, add_dx) if t is not None]
    for name, tensor in outputs:
        if tensor is None:
            continue
        if tensor.requires_grad:
            raise ValueError(f'{name} must be a non-autograd workspace tensor')
        interval = _interval(tensor)
        if any(_intersects(interval, other) for other in (*inputs, *used)):
            raise ValueError(f'{name} overlaps an input or another output')
        used.append(interval)
    constants = dict(F=Fuse, B=b, C=c, M=m, EPS=float(eps), R=cfg.rows,
                     S=triton.next_power_of_2(m), TILES=triton.cdiv(b*c, cfg.rows),
                     HAS_DB=db is not None, HAS_ADD=add_dx is not None,
                     ADD_START=add_dx_group_start, ADD_GROUPS=add_count,
                     SHIFTED=cfg.stats == 'shifted',
                     INTERLEAVE=cfg.schedule == 'interleave')
    signature = (tuple(x.shape), tuple(weight.shape), x.device,
                 db is not None, Fuse, float(eps), cfg,
                 None if add_dx is None else tuple(add_dx.shape), add_dx_group_start)
    return constants, signature, cfg


class PreparedNormBwd:
    """Metadata and small BxC reduction scratch for ordered-stream Norm BWD.

    Current data pointers are supplied at every launch; scratch is reused and
    must not be used concurrently by another stream. B=1 writes affine grads
    in the row kernel and needs neither scratch nor a second launch.
    """
    def __init__(self, constants, signature, config, partial_weight, partial_bias):
        self.constants, self.signature, self.config = constants, signature, config
        self.device, self.Fuse, self.eps = signature[2], signature[4], signature[5]
        self.partial_weight, self.partial_bias = partial_weight, partial_bias
        self.grid = (constants['F']*constants['TILES'],)
        self._last_binding = None

    def launch(self, primal_x, weight, primal_relu, grad_output, *,
               out_grad_input, out_grad_weight, out_grad_bias, add_dx=None):
        tensors = (primal_x, weight, primal_relu, grad_output,
                   out_grad_input, out_grad_weight, out_grad_bias, add_dx)
        binding = _binding_key(tensors)
        if binding != self._last_binding:
            _, signature, _ = _validate_norm_bwd(tensors, self.Fuse, self.eps,
                self.config, self.partial_weight, self.partial_bias,
                self.constants['ADD_START'])
            if signature != self.signature:
                raise ValueError('Norm BWD geometry or bias-output presence changed; prepare a new template')
            self._last_binding = binding
        self.launch_unchecked(primal_x, weight, primal_relu, grad_output,
            out_grad_input=out_grad_input, out_grad_weight=out_grad_weight,
            out_grad_bias=out_grad_bias, add_dx=add_dx)

    def launch_unchecked(self, primal_x, weight, primal_relu, grad_output, *,
                         out_grad_input, out_grad_weight, out_grad_bias, add_dx=None):
        const = self.constants
        pw = primal_x if self.partial_weight is None else self.partial_weight
        pb = primal_x if self.partial_bias is None else self.partial_bias
        db = primal_x if out_grad_bias is None else out_grad_bias
        add = primal_x if add_dx is None else add_dx
        with torch.cuda.device(self.device):
            _norm_bwd_rows[self.grid](primal_x, weight, primal_relu, grad_output,
                add, out_grad_input, pw, pb, out_grad_weight, db,
                **const, num_warps=self.config.num_warps)
            if const['B'] > 1:
                _norm_bwd_affine[(const['F'], triton.cdiv(const['C'], 32))](
                    pw, pb, out_grad_weight, db, B=const['B'], C=const['C'],
                    BC=32, BB=min(triton.next_power_of_2(const['B']), 32),
                    HAS_DB=const['HAS_DB'], num_warps=4)

    __call__ = launch


@torch.no_grad()
def prepare_norm_bwd_into(primal_x, weight, primal_relu, grad_output, *,
                          Fuse, eps=1e-5,
                          out_grad_input, out_grad_weight, out_grad_bias,
                          config=None, partial_weight=None, partial_bias=None,
                          add_dx=None, add_dx_group_start=0):
    tensors = (primal_x, weight, primal_relu, grad_output,
               out_grad_input, out_grad_weight, out_grad_bias, add_dx)
    const, signature, cfg = _validate_norm_bwd(tensors, Fuse, eps, config,
        partial_weight, partial_bias, add_dx_group_start)
    if const['B'] > 1:
        shape = (Fuse, const['B'], const['C'])
        if partial_weight is None:
            partial_weight = torch.empty(shape, device=primal_x.device, dtype=torch.float32)
        if out_grad_bias is not None and partial_bias is None:
            partial_bias = torch.empty(shape, device=primal_x.device, dtype=torch.float32)
    else:
        partial_weight = partial_bias = None
    prepared = PreparedNormBwd(const, signature, cfg, partial_weight, partial_bias)
    prepared._last_binding = _binding_key(tensors)
    return prepared


@torch.no_grad()
def norm_bwd_into(primal_x, weight, primal_relu, grad_output, *,
                  Fuse, eps=1e-5,
                  out_grad_input, out_grad_weight, out_grad_bias,
                  config=None, partial_weight=None, partial_bias=None,
                  add_dx=None, add_dx_group_start=0):
    """InstanceNorm+ReLU BWD into fixed outputs; no atomics or group loop.

    Use prepare_norm_bwd_into once and reuse its launch metadata to retain
    reduction scratch. The convenience call allocates scratch when B>1 and
    the caller did not provide partial_weight/partial_bias.

    add_dx contains compact physical groups starting at add_dx_group_start.
    It is added only to the final input-gradient store. The affine gradients
    continue to use the original gated upstream gradient, before this add.
    """
    prepared = prepare_norm_bwd_into(primal_x, weight, primal_relu, grad_output,
        Fuse=Fuse, eps=eps, out_grad_input=out_grad_input,
        out_grad_weight=out_grad_weight, out_grad_bias=out_grad_bias,
        config=config, partial_weight=partial_weight, partial_bias=partial_bias,
        add_dx=add_dx, add_dx_group_start=add_dx_group_start)
    prepared.launch_unchecked(primal_x, weight, primal_relu, grad_output,
        out_grad_input=out_grad_input, out_grad_weight=out_grad_weight,
        out_grad_bias=out_grad_bias, add_dx=add_dx)


@triton.jit
def _pipeline_pool_bwd_kernel(GO, DX, N: tl.constexpr, H: tl.constexpr,
                     W: tl.constexpr, HO: tl.constexpr, WO: tl.constexpr,
                     BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    plane = i // (H * W)
    row = (i // W) % H
    col = i % W
    included = valid & (row < 2 * HO) & (col < 2 * WO)
    source = plane * HO * WO + (row // 2) * WO + col // 2
    value = tl.load(GO + source, included, other=0.) * 0.25
    # Floor-mode pooling omits the final odd row/column: overwrite it with 0.
    tl.store(DX + i, value, valid)
