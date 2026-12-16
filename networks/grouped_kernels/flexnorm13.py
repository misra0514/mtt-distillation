"""Group-first, stateless FP32 InstanceNorm+ReLU for a fixed workspace.

Preferred interfaces: norm13_into / prepare_norm13_into write independent
primal, tangent and correction outputs. Stage 2+4 lives in flexnorm24.py.
Prepared templates receive current input/output tensors at every launch.

The legacy packed interface is retained below with its original semantics:

Physical group order, exactly as used by the Stage-1+3 Conv pipeline:
    mixed_x : [F*B,C,H,W] (or [F,B,C,H,W])
    mask[g] = 1: mixed_x[g] is primal norm input x (new FWD).
    mask[g] = 0: mixed_x[g] is ggI / ddx_norm (old DBWD).
    weight,bias: [F*C] or [F,C], in physical group order.
    old_x_norm, old_x_pool, old_dx_pool: compact old-group order.
    dd_weight,dd_bias: [D*C] or [D,C], in compact old-group order.

Returns (mixed_x_pool, dx_norm_d2):
    mixed_x_pool has EXACTLY mixed_x.shape and group order, containing
    FWD ReLU outputs in the 1 lanes and propagated ggO in the 0 lanes.
    dx_norm_d2 has the old_x_norm shape (compact old-group order), or None
    when D=0. It is gX, not ReLU(gX). No gGamma correction is computed.

Only H*W is normalized, using biased variance and no running statistics.
Uses saved post-ReLU output for the two DBWD gates. Inputs are read-only.
One Triton launch, no packing, no affine reduction buffer, no atomics.
Compatible with the contiguous-cohort masks [1,...,1,0,...,0] and the reverse.
"""
from dataclasses import dataclass
import math
import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class KernelConfig:
    rows: int = 1
    num_warps: int = 4
    dot: str = 'projected'  # stable projected dot, or experimental moments
    stats: str = 'centered' # centered or shifted (anchor for large DC offset)
    schedule: str = 'interleave' # interleave physical groups or group-major


@triton.jit
def _sum4(a, b, c, d, e, f, g, h):
    return a+e, b+f, c+g, d+h


@triton.jit
def _sum5(a, b, c, d, e, f, g, h, i, j):
    return a+f, b+g, c+h, d+i, e+j


@triton.jit
def _norm_stats(X, base, col, valid_row, M: tl.constexpr,
                EPS: tl.constexpr, SHIFTED: tl.constexpr):
    valid = valid_row[:, None] & (col[None, :] < M)
    x = tl.load(X + base[:, None] + col[None, :], valid, other=0.)
    if SHIFTED:
        anchor = tl.load(X + base, valid_row, other=0.)
        x = tl.where(valid, x-anchor[:, None], 0.)
    mean = tl.sum(x, 1) / M
    xc = tl.where(valid, x-mean[:, None], 0.)
    inv = tl.rsqrt(tl.sum(xc*xc, 1)/M+EPS)
    return xc*inv[:, None], inv


@triton.jit
def _store_fwd(z, gamma, BIAS, Y, off, affine, valid_row, valid,
               HAS_BIAS: tl.constexpr):
    a = z*gamma[:, None]
    if HAS_BIAS:
        beta = tl.load(BIAS+affine, valid_row, other=0.)
        a = a+beta[:, None]
    tl.store(Y+off, tl.maximum(a, 0.), valid)


@triton.jit
def _store_dbwd(z, inv, gamma, MIXED, OLD_OUT, OLD_DY, DDW, DDB,
                Y, GX, off, old_off, old_affine, valid_row, valid,
                M: tl.constexpr, R: tl.constexpr,
                HAS_DDW: tl.constexpr, HAS_DDB: tl.constexpr,
                PROJECTED: tl.constexpr):
    # h = ggI (arrives in the mixed stream from previous fused layer).
    # d = original norm upstream grad, after the first ReLU gate.
    h = tl.load(MIXED+off, valid, other=0.)
    gate = tl.load(OLD_OUT+old_off, valid, other=0.) > 0.
    d = tl.where(gate, tl.load(OLD_DY+old_off, valid, other=0.), 0.)
    if PROJECTED:
        sd, sdz, sh, shz = tl.reduce((d, d*z, h, h*z), 1, _sum4)
    else:
        sd, sdz, sh, shz, shd = tl.reduce((d, d*z, h, h*z, h*d), 1, _sum5)
    d0, dz, h0, hz = sd/M, sdz/M, sh/M, shz/M
    pd = d-d0[:, None]-z*dz[:, None]
    ph = h-h0[:, None]-z*hz[:, None]
    if PROJECTED:
        # Masked h is zero in padding, so no extra mask needed in this sum.
        q = tl.sum(h*pd, 1)/M
    else:
        q = shd/M-d0*h0-dz*hz
    scale = gamma*inv*inv
    if HAS_DDW:
        v = tl.load(DDW+old_affine, valid_row, other=0.)
        coeff = v*inv-scale*hz
    else:
        coeff = -scale*hz
    gx = pd*coeff[:, None]-scale[:, None]*(dz[:, None]*ph+z*q[:, None])
    ggo = ph*(gamma*inv)[:, None]
    if HAS_DDW:
        ggo = ggo+z*v[:, None]
    if HAS_DDB:
        t = tl.load(DDB+old_affine, valid_row, other=0.)
        ggo = ggo+t[:, None]
    # ReLU's derivative on the upstream-gradient path, NOT on gX.
    tl.store(Y+off, tl.where(gate, ggo, 0.), valid)
    tl.store(GX+old_off, gx, valid)


@triton.jit
def _packed_kernel(MIXED, W, BIAS, OLD_X, OLD_OUT, OLD_DY, DDW, DDB, Y, GX,
                   F: tl.constexpr, B: tl.constexpr, C: tl.constexpr,
                   M: tl.constexpr, EPS: tl.constexpr,
                   R: tl.constexpr, S: tl.constexpr, TILES: tl.constexpr,
                   NF: tl.constexpr, ND: tl.constexpr, OLD_START: tl.constexpr,
                   HAS_W: tl.constexpr, HAS_BIAS: tl.constexpr,
                   HAS_DDW: tl.constexpr, HAS_DDB: tl.constexpr,
                   SHIFTED: tl.constexpr, PROJECTED: tl.constexpr,
                   INTERLEAVE: tl.constexpr):
    pid = tl.program_id(0)
    if INTERLEAVE:
        g = pid % F
        tile = pid // F
    else:
        g = pid // TILES
        tile = pid % TILES
    r = tile*R+tl.arange(0, R)
    c = r % C
    valid_row = r < B*C
    col = tl.arange(0, S)
    valid = valid_row[:, None] & (col[None, :] < M)
    # Use int64 before multiplying by the spatial extent.
    row = g.to(tl.int64)*B*C+r.to(tl.int64)
    base = row*M
    off = base[:, None]+col[None, :]
    affine = g.to(tl.int64)*C+c
    gamma = tl.full((R,), 1., tl.float32)
    if HAS_W:
        gamma = tl.load(W+affine, valid_row, other=0.)

    if ND == 0:
        z, inv = _norm_stats(MIXED, base, col, valid_row, M, EPS, SHIFTED)
        _store_fwd(z, gamma, BIAS, Y, off, affine, valid_row, valid, HAS_BIAS)
    elif NF == 0:
        z, inv = _norm_stats(OLD_X, base, col, valid_row, M, EPS, SHIFTED)
        _store_dbwd(z, inv, gamma, MIXED, OLD_OUT, OLD_DY, DDW, DDB,
                    Y, GX, off, off, affine, valid_row, valid, M, R,
                    HAS_DDW, HAS_DDB, PROJECTED)
    else:
        # Cohort selection uses scalar arithmetic; no device mask or routing
        # tensor. All lanes of this CTA always belong to the same group.
        if OLD_START == 0:
            is_old = g < ND
        else:
            is_old = g >= OLD_START
        og = g-OLD_START
        old_base = (og.to(tl.int64)*B*C+r.to(tl.int64))*M
        if is_old:
            src = OLD_X
            src_base = old_base
        else:
            src = MIXED
            src_base = base
        # Shared normalization instruction structure, different primal data.
        z, inv = _norm_stats(src, src_base, col, valid_row, M, EPS, SHIFTED)
        if is_old:
            old_off = old_base[:, None]+col[None, :]
            old_affine = og.to(tl.int64)*C+c
            _store_dbwd(z, inv, gamma, MIXED, OLD_OUT, OLD_DY, DDW, DDB,
                        Y, GX, off, old_off, old_affine, valid_row, valid,
                        M, R, HAS_DDW, HAS_DDB, PROJECTED)
        else:
            _store_fwd(z, gamma, BIAS, Y, off, affine, valid_row, valid, HAS_BIAS)


def _mask_info(mask):
    if not isinstance(mask, (tuple, list)) or not mask:
        raise ValueError('fuse_mask_list must be a nonempty Python list/tuple of 0/1')
    if any(not isinstance(v, int) or v not in (0, 1) for v in mask):
        raise ValueError('fuse_mask_list entries must be Python 0/1 (1=FWD,0=DBWD)')
    f = len(mask)
    nf = sum(mask)
    nd = f-nf
    # Single contiguous range of old groups; forward groups must also be
    # contiguous, so either 1100 or 0011 (or a single pure stage).
    m = tuple(mask)
    if m == (1,)*nf+(0,)*nd:
        return f,nf,nd,nf if nd else 0
    if m == (0,)*nd+(1,)*nf:
        return f,nf,nd,0
    raise ValueError('mask must have contiguous cohorts: 1100 or 0011')


def _check(t, device, name, *, required=False):
    if t is None and not required:
        return
    if (not isinstance(t, torch.Tensor) or not t.is_cuda or t.device != device
            or t.dtype != torch.float32 or not t.is_contiguous()):
        raise ValueError(f'{name} must be a contiguous FP32 CUDA tensor on {device}')


def _vec(t, n, c, device, name):
    _check(t, device, name)
    if t is not None and tuple(t.shape) not in ((n*c,), (n,c)):
        raise ValueError(f'{name} must be [{n*c}] or [{n},{c}]')


def _act_shape(t, f):
    if t.ndim == 4:
        fb,c,h,w = t.shape
        if fb % f:
            raise ValueError('mixed_x leading dim must be divisible by len(fuse_mask_list)')
        return fb//f,c,h,w,4
    if t.ndim == 5:
        g,b,c,h,w = t.shape
        if g != f:
            raise ValueError('mixed_x leading group dim must equal len(fuse_mask_list)')
        return b,c,h,w,5
    raise ValueError('mixed_x must have shape [F*B,C,H,W] or [F,B,C,H,W]')


def _shape_for(n,b,c,h,w,ndim):
    return (n*b,c,h,w) if ndim == 4 else (n,b,c,h,w)


def _check_out(t, shape, device, name):
    _check(t, device, name, required=True)
    if tuple(t.shape) != tuple(shape):
        raise ValueError(f'{name} must have shape {shape}')


class PreparedPackedNorm13:
    """Reusable buffers and launch metadata (suitable for CUDA Graph capture).

    launch() overwrites the same output buffers on the current stream.
    Inputs/output buffers must not be modified while the kernel is in flight.
    """
    def __init__(self, args, constants, outputs, grid, num_warps, device):
        self.args = args
        self.constants = constants
        self.outputs = outputs
        self.grid = grid
        self.num_warps = num_warps
        self.device = device

    def launch(self):
        with torch.cuda.device(self.device):
            _packed_kernel[self.grid](*self.args, **self.constants,
                                      num_warps=self.num_warps)
        return self.outputs

    __call__ = launch


@torch.no_grad()
def prepare_insNormNRelu_fwd_double_bwd(
    mixed_x, weight, bias, *, old_x_norm=None, old_x_pool=None,
    old_dx_pool=None, dd_weight=None, dd_bias=None, fuse_mask_list,
    eps=1e-5, layout='f_f', config=None, out=None, correction_out=None,
):
    """Validate, allocate outputs and prepare one launch; no input copies.

    old_* tensors must be compact in ascending physical zero-lane order.
    old tensors may use either supported rank, but must have the same shape
    as each other. correction_out follows old_x_norm's rank.
    Optional out/correction_out must be disjoint from all inputs/each other.
    """
    if layout != 'f_f':
        raise ValueError('only group-first f_f layout is supported')
    if not isinstance(mixed_x, torch.Tensor) or not mixed_x.is_cuda:
        raise ValueError('mixed_x must be a CUDA tensor')
    device = mixed_x.device
    _check(mixed_x, device, 'mixed_x', required=True)
    f,nf,nd,old_start = _mask_info(fuse_mask_list)
    b,c,h,w,rank = _act_shape(mixed_x, f)
    m = h*w
    if min(b,c,h,w) <= 0 or m <= 1:
        raise ValueError('positive dimensions and H*W > 1 required')
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError('eps must be finite and positive')
    _vec(weight,f,c,device,'weight')
    _vec(bias,f,c,device,'bias')
    old_shape = None
    if nd:
        for t,name in ((old_x_norm,'old_x_norm'),(old_x_pool,'old_x_pool'),
                       (old_dx_pool,'old_dx_pool')):
            _check(t, device, name, required=True)
            if tuple(t.shape) not in (_shape_for(nd,b,c,h,w,4), _shape_for(nd,b,c,h,w,5)):
                raise ValueError(f'{name} must contain {nd} compact old groups with per-group shape {(b,c,h,w)}')
        old_shape = tuple(old_x_norm.shape)
        if tuple(old_x_pool.shape) != old_shape or tuple(old_dx_pool.shape) != old_shape:
            raise ValueError('old_x_norm, old_x_pool and old_dx_pool must have the same shape')
        _vec(dd_weight,nd,c,device,'dd_weight')
        _vec(dd_bias,nd,c,device,'dd_bias')
    elif any(t is not None for t in (old_x_norm,old_x_pool,old_dx_pool,dd_weight,dd_bias,correction_out)):
        raise ValueError('old inputs/correction_out are not used by an all-forward mask')
    cfg = KernelConfig() if config is None else config
    if not isinstance(cfg, KernelConfig):
        raise TypeError('config must be KernelConfig')
    if cfg.rows not in (1,2,4,8,16,32) or cfg.num_warps not in (1,2,4,8):
        raise ValueError('rows must be 1/2/4/8/16/32 and num_warps 1/2/4/8')
    if cfg.dot not in ('projected','moments') or cfg.stats not in ('centered','shifted') or cfg.schedule not in ('interleave','group'):
        raise ValueError('invalid config.dot/stats/schedule')
    s = triton.next_power_of_2(m)
    # Bounded full-row implementation; no multi-CTA spatial fallback yet.
    if cfg.rows*s > 16384:
        raise ValueError('rows*next_power_of_2(H*W)>16384: reduce rows; large spatial fallback not implemented')
    tiles = triton.cdiv(b*c,cfg.rows)
    if out is None:
        out = torch.empty_like(mixed_x)
    else:
        _check_out(out,mixed_x.shape,device,'out')
    if nd:
        if correction_out is None:
            correction_out = torch.empty_like(old_x_norm)
        else:
            _check_out(correction_out,old_shape,device,'correction_out')
    # Conservative no-alias check for user-supplied outputs: disallow sharing
    # the same backing allocation even when the slices would be disjoint.
    inputs = (mixed_x,weight,bias,old_x_norm,old_x_pool,old_dx_pool,dd_weight,dd_bias)
    used = {t.untyped_storage().data_ptr() for t in inputs if t is not None}
    for t in (out,correction_out):
        if t is not None:
            addr = t.untyped_storage().data_ptr()
            if addr in used:
                raise ValueError('output buffers must not alias inputs or each other')
            used.add(addr)
    def ptr(t):
        return mixed_x if t is None else t
    args = tuple(ptr(t) for t in (*inputs,out,correction_out))
    constants = dict(F=f,B=b,C=c,M=m,EPS=float(eps),R=cfg.rows,S=s,TILES=tiles,
                     NF=nf,ND=nd,OLD_START=old_start,HAS_W=weight is not None,
                     HAS_BIAS=bias is not None,HAS_DDW=dd_weight is not None,
                     HAS_DDB=dd_bias is not None,SHIFTED=cfg.stats=='shifted',
                     PROJECTED=cfg.dot=='projected',INTERLEAVE=cfg.schedule=='interleave')
    return PreparedPackedNorm13(args,constants,(out,correction_out),
                                (f*tiles,),cfg.num_warps,device)


@torch.no_grad()
def insNormNRelu_fwd_double_bwd(
    mixed_x, weight, bias, *, old_x_norm=None, old_x_pool=None,
    old_dx_pool=None, dd_weight=None, dd_bias=None, fuse_mask_list,
    eps=1e-5, layout='f_f', config=None, out=None, correction_out=None,
):
    """Single-launch packed FWD + DBWD. Return (mixed_x_pool, dx_norm_d2)."""
    return prepare_insNormNRelu_fwd_double_bwd(
        mixed_x,weight,bias,old_x_norm=old_x_norm,old_x_pool=old_x_pool,
        old_dx_pool=old_dx_pool,dd_weight=dd_weight,dd_bias=dd_bias,
        fuse_mask_list=fuse_mask_list,eps=eps,layout=layout,config=config,
        out=out,correction_out=correction_out).launch()


flexnorm13_packed_relu = insNormNRelu_fwd_double_bwd


# Fixed-workspace APIs. The legacy packed entrypoints above are retained.
# In the new flow every physical group keeps its primal activation, while
# tangents and corrections contain only the old cohort. No concatenation is
# needed on either side of this kernel.


@triton.jit
def _separate_kernel(PRIMAL, TANGENT, W, BIAS, OLD_OUT, OLD_DY, DDW, DDB,
                     Y, TY, GX,
                     F: tl.constexpr, B: tl.constexpr, C: tl.constexpr,
                     M: tl.constexpr, EPS: tl.constexpr,
                     R: tl.constexpr, S: tl.constexpr, TILES: tl.constexpr,
                     NF: tl.constexpr, ND: tl.constexpr, OLD_START: tl.constexpr,
                     HAS_W: tl.constexpr, HAS_BIAS: tl.constexpr,
                     HAS_DDW: tl.constexpr, HAS_DDB: tl.constexpr,
                     SHIFTED: tl.constexpr, PROJECTED: tl.constexpr,
                     INTERLEAVE: tl.constexpr):
    pid = tl.program_id(0)
    if INTERLEAVE:
        g, tile = pid % F, pid // F
    else:
        g, tile = pid // TILES, pid % TILES
    r = tile*R+tl.arange(0, R)
    c = r % C
    valid_row = r < B*C
    col = tl.arange(0, S)
    valid = valid_row[:, None] & (col[None, :] < M)
    base = (g.to(tl.int64)*B*C+r.to(tl.int64))*M
    off = base[:, None]+col[None, :]
    affine = g.to(tl.int64)*C+c
    gamma = tl.full((R,), 1., tl.float32)
    if HAS_W:
        gamma = tl.load(W+affine, valid_row, other=0.)
    # Both roles normalize primal_x at the same physical group position.
    # This removes the source-pointer selection required by the packed API.
    z, inv = _norm_stats(PRIMAL, base, col, valid_row, M, EPS, SHIFTED)
    if ND == 0:
        _store_fwd(z, gamma, BIAS, Y, off, affine, valid_row, valid, HAS_BIAS)
    elif NF == 0:
        _store_dbwd(z, inv, gamma, TANGENT, OLD_OUT, OLD_DY, DDW, DDB,
                    TY, GX, off, off, affine, valid_row, valid,
                    M, R, HAS_DDW, HAS_DDB, PROJECTED)
    else:
        if OLD_START == 0:
            is_old = g < ND
        else:
            is_old = g >= OLD_START
        if is_old:
            og = g-OLD_START
            old_base = (og.to(tl.int64)*B*C+r.to(tl.int64))*M
            old_off = old_base[:, None]+col[None, :]
            old_affine = og.to(tl.int64)*C+c
            _store_dbwd(z, inv, gamma, TANGENT, OLD_OUT, OLD_DY, DDW, DDB,
                        TY, GX, old_off, old_off, old_affine, valid_row, valid,
                        M, R, HAS_DDW, HAS_DDB, PROJECTED)
        else:
            _store_fwd(z, gamma, BIAS, Y, off, affine, valid_row, valid, HAS_BIAS)


def _config(config, spatial):
    cfg = KernelConfig() if config is None else config
    if not isinstance(cfg, KernelConfig):
        raise TypeError('config must be KernelConfig')
    if cfg.rows not in (1, 2, 4, 8, 16, 32) or cfg.num_warps not in (1, 2, 4, 8):
        raise ValueError('rows must be 1/2/4/8/16/32 and num_warps 1/2/4/8')
    if (cfg.dot not in ('projected', 'moments')
            or cfg.stats not in ('centered', 'shifted')
            or cfg.schedule not in ('interleave', 'group')):
        raise ValueError('invalid config.dot/stats/schedule')
    if cfg.rows*triton.next_power_of_2(spatial) > 16384:
        raise ValueError('rows*next_power_of_2(H*W)>16384: reduce rows; '
                         'this implementation requires full spatial rows')
    return cfg


def _interval(t):
    start = t.data_ptr()
    return start, start+t.numel()*t.element_size()


def _intersects(a, b):
    return max(a[0], b[0]) < min(a[1], b[1])


def _binding_key(tensors):
    # No tensor references are captured in a cached template.
    return tuple(None if t is None else
                 (t.data_ptr(), tuple(t.shape), tuple(t.stride()),
                  t.device, t.dtype, bool(t.requires_grad)) for t in tensors)


def _norm13_tensors(primal_x, tangent_x, weight, bias, old_x_pool, old_dx_pool,
                    dd_weight, dd_bias, out_primal, out_tangent, out_correction):
    return (primal_x, tangent_x, weight, bias, old_x_pool, old_dx_pool,
            dd_weight, dd_bias, out_primal, out_tangent, out_correction)


def _validate_norm13(tensors, mask, eps, config, layout):
    if layout != 'f_f':
        raise ValueError('only group-first f_f layout is supported')
    x, h, weight, bias, old_out, old_dy, ddw, ddb, y, ty, gx = tensors
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        raise ValueError('primal_x must be a CUDA tensor')
    device = x.device
    _check(x, device, 'primal_x', required=True)
    f, nf, nd, old_start = _mask_info(mask)
    b, c, height, width, rank = _act_shape(x, f)
    m = height*width
    if min(b, c, height, width) <= 0 or m <= 1:
        raise ValueError('positive dimensions and H*W > 1 required')
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError('eps must be finite and positive')
    _vec(weight, f, c, device, 'weight')
    _vec(bias, f, c, device, 'bias')
    _check_out(y, x.shape, device, 'out_primal')
    if nd:
        old_shapes = (_shape_for(nd, b, c, height, width, 4),
                      _shape_for(nd, b, c, height, width, 5))
        for name, tensor in (('tangent_x', h), ('old_x_pool', old_out),
                             ('old_dx_pool', old_dy)):
            _check(tensor, device, name, required=True)
            if tuple(tensor.shape) not in old_shapes:
                raise ValueError(f'{name} must contain {nd} compact old groups')
        _vec(ddw, nd, c, device, 'dd_weight')
        _vec(ddb, nd, c, device, 'dd_bias')
        _check_out(ty, h.shape, device, 'out_tangent')
        _check_out(gx, h.shape, device, 'out_correction')
    elif any(t is not None for t in (h, old_out, old_dy, ddw, ddb, ty, gx)):
        raise ValueError('an all-forward mask has no old inputs or compact outputs')
    cfg = _config(config, m)
    for name, output in (('out_primal', y), ('out_tangent', ty), ('out_correction', gx)):
        if output is not None and output.requires_grad:
            raise ValueError(f'{name} must be a non-autograd workspace tensor')
    # Protect all primal slots against compact output writes. For the primal
    # output itself only the new cohort is written: old_out may legitimately
    # be the old cohort view of y. Checking whole storage would reject this.
    primal_range = _interval(y)
    inputs = [t for t in tensors[:8] if t is not None]
    writes = []
    if nf:
        new_start = nd if old_start == 0 and nd else 0
        group_bytes = b*c*m*y.element_size()
        new_range = (primal_range[0]+new_start*group_bytes,
                     primal_range[0]+(new_start+nf)*group_bytes)
        writes.append(('out_primal new cohort', new_range))
    for name, output in (('out_tangent', ty), ('out_correction', gx)):
        if output is not None:
            region = _interval(output)
            if _intersects(region, primal_range):
                raise ValueError(f'{name} overlaps live primal output slots')
            writes.append((name, region))
    for index, (name, region) in enumerate(writes):
        if any(_intersects(region, _interval(t)) for t in inputs):
            raise ValueError(f'{name} overlaps a live input')
        if any(_intersects(region, previous) for _, previous in writes[:index]):
            raise ValueError(f'{name} overlaps another output')
    constants = dict(F=f, B=b, C=c, M=m, EPS=float(eps), R=cfg.rows,
                     S=triton.next_power_of_2(m), TILES=triton.cdiv(b*c, cfg.rows),
                     NF=nf, ND=nd, OLD_START=old_start, HAS_W=weight is not None,
                     HAS_BIAS=bias is not None, HAS_DDW=ddw is not None,
                     HAS_DDB=ddb is not None, SHIFTED=cfg.stats == 'shifted',
                     PROJECTED=cfg.dot == 'projected', INTERLEAVE=cfg.schedule == 'interleave')
    # Rank matters to public output validation even when flat kernel strides
    # happen to be identical. Tensor addresses are deliberately excluded.
    signature = (tuple(x.shape), None if h is None else tuple(h.shape),
                 device, tuple(t is not None for t in tensors), tuple(mask), float(eps), cfg)
    return constants, signature, cfg


class PreparedNorm13:
    """Reusable launch metadata; current tensor pointers are passed each call.

    launch() validates changed bindings, including legal old-output aliases.
    launch_unchecked() is the hot path for a workspace whose geometry, dtype,
    aliases and seed presence were already validated by the model/provider.
    Neither method stores tensors or reuses a prior call's seed pointers.
    """
    def __init__(self, constants, signature, config, mask, eps, layout):
        self.constants = constants
        self.signature = signature
        self.config = config
        self.mask = tuple(mask)
        self.eps = float(eps)
        self.layout = layout
        self.device = signature[2]
        self.grid = (constants['F']*constants['TILES'],)
        self._last_binding = None

    def launch(self, primal_x, tangent_x, weight, bias, *, old_x_pool=None,
               old_dx_pool=None, dd_weight=None, dd_bias=None,
               out_primal, out_tangent=None, out_correction=None):
        tensors = _norm13_tensors(primal_x, tangent_x, weight, bias, old_x_pool,
                                 old_dx_pool, dd_weight, dd_bias, out_primal,
                                 out_tangent, out_correction)
        binding = _binding_key(tensors)
        if binding != self._last_binding:
            _, signature, _ = _validate_norm13(tensors, self.mask, self.eps,
                                               self.config, self.layout)
            if signature != self.signature:
                raise ValueError('Norm13 geometry or optional-input presence changed; prepare a new template')
            self._last_binding = binding
        self.launch_unchecked(primal_x, tangent_x, weight, bias,
            old_x_pool=old_x_pool, old_dx_pool=old_dx_pool,
            dd_weight=dd_weight, dd_bias=dd_bias,
            out_primal=out_primal, out_tangent=out_tangent, out_correction=out_correction)

    def launch_unchecked(self, primal_x, tangent_x, weight, bias, *, old_x_pool=None,
                         old_dx_pool=None, dd_weight=None, dd_bias=None,
                         out_primal, out_tangent=None, out_correction=None):
        tensors = _norm13_tensors(primal_x, tangent_x, weight, bias, old_x_pool,
                                 old_dx_pool, dd_weight, dd_bias, out_primal,
                                 out_tangent, out_correction)
        args = tuple(primal_x if t is None else t for t in tensors)
        with torch.cuda.device(self.device):
            _separate_kernel[self.grid](*args, **self.constants,
                                       num_warps=self.config.num_warps)

    __call__ = launch


@torch.no_grad()
def prepare_norm13_into(primal_x, tangent_x, weight, bias, *, old_x_pool=None,
                        old_dx_pool=None, dd_weight=None, dd_bias=None,
                        fuse_mask_list, eps=1e-5,
                        out_primal, out_tangent=None, out_correction=None,
                        config=None, layout='f_f'):
    tensors = _norm13_tensors(primal_x, tangent_x, weight, bias, old_x_pool,
                             old_dx_pool, dd_weight, dd_bias, out_primal,
                             out_tangent, out_correction)
    constants, signature, cfg = _validate_norm13(tensors, fuse_mask_list, eps, config, layout)
    prepared = PreparedNorm13(constants, signature, cfg, fuse_mask_list, eps, layout)
    prepared._last_binding = _binding_key(tensors)
    return prepared


@torch.no_grad()
def norm13_into(primal_x, tangent_x, weight, bias, *, old_x_pool=None,
                old_dx_pool=None, dd_weight=None, dd_bias=None,
                fuse_mask_list, eps=1e-5,
                out_primal, out_tangent=None, out_correction=None,
                config=None, layout='f_f'):
    """One launch, separate outputs, writes only the FWD primal cohort."""
    prepared = prepare_norm13_into(primal_x, tangent_x, weight, bias,
        old_x_pool=old_x_pool, old_dx_pool=old_dx_pool,
        dd_weight=dd_weight, dd_bias=dd_bias, fuse_mask_list=fuse_mask_list,
        eps=eps, out_primal=out_primal, out_tangent=out_tangent,
        out_correction=out_correction, config=config, layout=layout)
    prepared.launch_unchecked(primal_x, tangent_x, weight, bias,
        old_x_pool=old_x_pool, old_dx_pool=old_dx_pool,
        dd_weight=dd_weight, dd_bias=dd_bias,
        out_primal=out_primal, out_tangent=out_tangent, out_correction=out_correction)


# Pool13 and the shared CE kernel used by both stages.
@triton.jit
def _pipeline_pool13_kernel(P, T, OP, OT, B: tl.constexpr, C: tl.constexpr,
                   H: tl.constexpr, W: tl.constexpr,
                   HO: tl.constexpr, WO: tl.constexpr,
                   NF: tl.constexpr, NEW_START: tl.constexpr,
                   BLOCK: tl.constexpr):
    # All threads in a program belong to one stage and model group.
    group = tl.program_id(1)
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = i < B * C * HO * WO
    plane = i // (HO * WO)
    row = (i // WO) % HO
    col = i % WO
    source_offset = plane * H * W + row * (2 * W) + 2 * col
    if group < NF:
        physical = (group + NEW_START).to(tl.int64)
        source = P + physical * B * C * H * W
        destination = OP + physical * B * C * HO * WO
    else:
        old = (group - NF).to(tl.int64)
        source = T + old * B * C * H * W
        destination = OT + old * B * C * HO * WO
    a = tl.load(source + source_offset, valid, other=0.)
    b = tl.load(source + source_offset + 1, valid, other=0.)
    c = tl.load(source + source_offset + W, valid, other=0.)
    d = tl.load(source + source_offset + W + 1, valid, other=0.)
    tl.store(destination + i, (a + b + c + d) * 0.25, valid)


@triton.jit
def _pipeline_ce_kernel(X, V, TARGET, OUT, N: tl.constexpr, K: tl.constexpr,
               B: tl.constexpr, SECOND: tl.constexpr,
               ROWS: tl.constexpr, COLS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, COLS)
    valid = (row[:, None] < N) & (col[None, :] < K)
    offset = row[:, None].to(tl.int64) * K + col[None, :]
    x = tl.load(X + offset, valid, other=-float('inf'))
    maximum = tl.max(x, 1)
    p = tl.exp(x - maximum[:, None])
    p = tl.where(valid, p, 0.)
    p = p / tl.sum(p, 1)[:, None]
    if SECOND:
        v = tl.load(V + offset, valid, other=0.)
        dot = tl.sum(p * v, 1)
        result = p * (v - dot[:, None]) / B
    else:
        target = tl.load(TARGET + row, row < N, other=0)
        tl.device_assert((row >= N) | ((target >= 0) & (target < K)),
                         'cross-entropy target is outside [0, K)')
        result = (p - (col[None, :] == target[:, None]).to(tl.float32)) / B
    tl.store(OUT + offset, result, valid)


def __getattr__(name):
    """Support older callers of the combined module, including the benchmark."""
    if name in ('PreparedNormBwd', 'prepare_norm_bwd_into', 'norm_bwd_into',
                '_pipeline_pool_bwd_kernel'):
        from importlib import import_module
        mod = import_module('.flexnorm24', __package__) if __package__ else import_module('flexnorm24')
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
