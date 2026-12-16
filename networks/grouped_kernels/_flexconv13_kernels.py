"""Launch helpers for group-first convolution FWD + DBWD.

The arithmetic kernels and candidate schedules retain the supplied version.
Into-style entry points accept separate persistent O, ggO and gI destinations;
the legacy packed-output entry remains available. Transform/DBWD scratch is
still managed by the original algorithms and may allocate within a call.
"""

from dataclasses import dataclass, replace
from functools import partial
from types import FunctionType

import torch
import triton
import triton.language as tl

from . import grouped_conv_double_bwd as dbwd
from . import flexconv24 as conv24
from .grouped_conv_double_bwd import (
    _dbwd_dot,
    _f4_pack_x,
    _f4_spatial_out,
    _pack_tiles_all,
    _win_out,
)

try:
    from ._fwd_optimized import OPTIMIZED_ALGORITHMS, optimized_forward
except ModuleNotFoundError as exc:
    if exc.name != f"{__package__}._fwd_optimized":
        raise
    OPTIMIZED_ALGORITHMS = ()
    optimized_forward = None


# Standalone direct and packed forward kernels.


def configs():
    return [triton.Config(dict(TM=m, TN=n, TK=k, RS_LOOP=rs), num_warps=warps, num_stages=stages)
            for rs in (False, True) for m,n,k,warps,stages in (
                (16,64,32,4,2), (32,64,32,4,3), (32,128,32,4,3),
                (64,64,32,4,3), (32,64,64,4,3), (64,128,32,8,3))]


@triton.jit
def _conv_kernel(X, Weight, Bias, Y, G:tl.constexpr, B:tl.constexpr,
          C:tl.constexpr,H:tl.constexpr,W:tl.constexpr,O:tl.constexpr,
          R:tl.constexpr,S:tl.constexpr,P:tl.constexpr,Q:tl.constexpr,
          SH:tl.constexpr,SW:tl.constexpr,PH:tl.constexpr,PW:tl.constexpr,
          DH:tl.constexpr,DW:tl.constexpr,BIAS:tl.constexpr,
          PRECISION:tl.constexpr,TM:tl.constexpr,TN:tl.constexpr,
          TK:tl.constexpr,RS_LOOP:tl.constexpr,MERGE_BATCH:tl.constexpr,
          ADD_OUTPUT:tl.constexpr=False):
    pid = tl.program_id(0)
    if MERGE_BATCH:
        g = tl.program_id(1)
        count:tl.constexpr = B*P*Q
    else:
        gb = tl.program_id(1)
        g = gb // B
        count:tl.constexpr = P*Q
    nm, nn = tl.cdiv(O,TM), tl.cdiv(count,TN)
    chunk = pid // (4*nn)
    first = chunk*4
    actual = tl.minimum(nm-first,4)
    mi = first + (pid % (4*nn)) % actual
    ni = (pid % (4*nn)) // actual
    oc = mi*TM + tl.arange(0,TM)
    n = ni*TN + tl.arange(0,TN)
    if MERGE_BATCH:
        image = g*B + n//(P*Q)
        pos = n%(P*Q)
        xp = X + image[None,:]*C*H*W
        yp = Y + image[None,:]*O*P*Q
    else:
        pos = n
        xp = X + gb*C*H*W
        yp = Y + gb*O*P*Q
    ih0, iw0 = pos//Q*SH-PH, pos%Q*SW-PW
    kk = tl.arange(0,TK)
    wp = Weight + g*O*C*R*S
    acc = tl.zeros((TM,TN),tl.float32)
    if RS_LOOP:
        for cb in range(tl.cdiv(C,TK)):
            ci = cb*TK+kk
            for r in tl.static_range(R):
                for s in tl.static_range(S):
                    ih, iw = ih0+r*DH, iw0+s*DW
                    a = tl.load(wp+oc[:,None]*(C*R*S)+ci[None,:]*(R*S)+r*S+s,
                                (oc[:,None]<O)&(ci[None,:]<C),0)
                    v = tl.load(xp+ci[:,None]*H*W+ih[None,:]*W+iw[None,:],
                                (ci[:,None]<C)&(n[None,:]<count)&
                                (ih[None,:]>=0)&(ih[None,:]<H)&
                                (iw[None,:]>=0)&(iw[None,:]<W),0)
                    acc = tl.dot(a,v,acc,input_precision=PRECISION)
    else:
        for kb in range(tl.cdiv(C*R*S,TK)):
            k = kb*TK+kk
            ci, r, s = k//(R*S), (k//S)%R, k%S
            ih = ih0[None,:]+r[:,None]*DH
            iw = iw0[None,:]+s[:,None]*DW
            a = tl.load(wp+oc[:,None]*(C*R*S)+k[None,:],
                        (oc[:,None]<O)&(k[None,:]<C*R*S),0)
            v = tl.load(xp+ci[:,None]*H*W+ih*W+iw,
                        (k[:,None]<C*R*S)&(n[None,:]<count)&
                        (ih>=0)&(ih<H)&(iw>=0)&(iw<W),0)
            acc = tl.dot(a,v,acc,input_precision=PRECISION)
    if ADD_OUTPUT:
        acc += tl.load(yp+oc[:,None]*(P*Q)+pos[None,:],
                       (oc[:,None]<O)&(n[None,:]<count),0)
    if BIAS:
        acc += tl.load(Bias+g*O+oc,oc<O,0)[:,None]
    tl.store(yp+oc[:,None]*(P*Q)+pos[None,:],acc,
             (oc[:,None]<O)&(n[None,:]<count))


_tune_key = ['G','B','C','H','W','O','R','S','P','Q','SH','SW','PH','PW','DH','DW','BIAS','PRECISION']
_conv = triton.autotune(configs=configs(), key=_tune_key)(_conv_kernel)
_conv_batch_tile = triton.autotune(configs=configs(), key=_tune_key)(_conv_kernel)


def pair(v):
    if isinstance(v,int):
        return v,v
    if len(v)!=2 or any(not isinstance(i,int) for i in v):
        raise ValueError('Expected an int or pair of ints')
    return tuple(v)


NEW_ALGORITHMS = ('packed_bmm','packed_gemm32','packed_gemm64','position16','position32')
ALGORITHMS = ('image_tile','batch_tile') + NEW_ALGORITHMS + OPTIMIZED_ALGORITHMS


def candidate_algorithms(p, q, dtype=torch.float32, precision='ieee'):
    """New candidates applicable to this DP; no shape-specific winner selection."""
    if dtype != torch.float32 or precision != 'ieee':
        return ()
    return NEW_ALGORITHMS if p*q <= 16 else NEW_ALGORITHMS[:3]


def benchmark_algorithms(p, q, dtype, precision):
    candidates = ('image_tile', 'batch_tile')
    if dtype == torch.float32 and precision == 'ieee':
        candidates += candidate_algorithms(p, q, dtype, precision) + OPTIMIZED_ALGORITHMS
    return candidates


def grouped_conv2d(x, weight, bias=None, stride=1, padding=0,
                   dilation=1, groups=1, precision='ieee', *,
                   algorithm='image_tile', workspace_mb=256, out=None):
    """X [G*B,C,H,W], W [G,O,C,R,S], bias [G,O] -> [G*B,O,P,Q].

    Legacy image_tile (default) and batch_tile unchanged. New algorithms opt-in.
    workspace_mb bounds explicit Winograd, packed BMM, and phase-pack tensors.
    Output, library scratch, and torch_channels_last are outside this bound.
    """
    if x.ndim != 4 or weight.ndim != 5:
        raise ValueError('Expected x=[G*B,C,H,W], weight=[G,O,C,R,S]')
    if not isinstance(groups, int) or groups <= 0:
        raise ValueError('groups must be a positive integer')
    n, c, h, w = x.shape
    gw, o, cw, r, s = weight.shape
    g = groups
    if n % g != 0:
        raise ValueError('x.shape[0] must be divisible by groups')
    b = n // g
    if g != gw or c != cw or min(*x.shape, *weight.shape) <= 0:
        raise ValueError('Invalid shapes or mismatched group/channel dimensions')
    sh,sw=pair(stride); ph,pw=pair(padding); dh,dw=pair(dilation)
    if min(sh,sw,dh,dw)<=0 or min(ph,pw)<0:
        raise ValueError('Invalid convolution parameters')
    p=(h+2*ph-dh*(r-1)-1)//sh+1
    q=(w+2*pw-dw*(s-1)-1)//sw+1
    if min(p,q)<=0 or g*b>65535:
        raise ValueError('Invalid output size or G*B exceeds CUDA grid.y limit')
    tensors=[x,weight]+([] if bias is None else [bias])
    if bias is not None and tuple(bias.shape)!=(g,o):
        raise ValueError('Bias must have shape [G,O]')
    if x.dtype not in (torch.float16,torch.bfloat16,torch.float32):
        raise TypeError('Supported dtypes: float16, bfloat16, float32')
    for t in tensors:
        if not t.is_cuda or t.device!=x.device or t.dtype!=x.dtype or not t.is_contiguous():
            raise ValueError('All tensors must be contiguous CUDA tensors on same device/dtype')
        if torch.is_grad_enabled() and t.requires_grad:
            raise RuntimeError('Forward-only kernel: autograd is not implemented')
    if precision not in ('ieee','tf32','tf32x3'):
        raise ValueError('Invalid precision')
    if algorithm not in ALGORITHMS:
        raise ValueError(f'Unknown algorithm {algorithm}; expected one of {ALGORITHMS}')
    if max(x.numel(),weight.numel(),n*o*p*q)>=2**31:
        raise ValueError('Tensor too large for int32 indexing')
    if out is not None and (out.shape != (n, o, p, q) or out.device != x.device
                            or out.dtype != x.dtype or not out.is_contiguous()):
        raise ValueError('out must be contiguous [G*B,O,P,Q] on the input device and dtype')
    if algorithm in OPTIMIZED_ALGORITHMS:
        if x.dtype != torch.float32 or precision != 'ieee':
            raise ValueError('Optimized candidates require FP32 IEEE')
        result = optimized_forward(x, weight, bias, (g,b,c,o,h,w,r,s,p,q),
                                   (sh,sw,ph,pw,dh,dw), algorithm, workspace_mb)
        return result if out is None else out.copy_(result)
    if algorithm in NEW_ALGORITHMS:
        if algorithm not in candidate_algorithms(p,q,x.dtype,precision):
            raise ValueError('New candidates require FP32 IEEE; position requires P*Q<=16')
        if algorithm == 'packed_bmm' and (torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != 'highest'):
            raise ValueError('packed_bmm requires FP32 matmul precision highest and TF32 disabled')
        return _new_forward(x,weight,bias,(g,b,c,o,h,w,r,s,p,q),
                            (sh,sw,ph,pw,dh,dw),algorithm,workspace_mb,out=out)
    merge_batch = algorithm == 'batch_tile'
    kernel = _conv_batch_tile if merge_batch else _conv
    positions, slices = (b*p*q, g) if merge_batch else (p*q, n)
    with torch.cuda.device(x.device):
        y = x.new_empty((n, o, p, q)) if out is None else out
        grid = lambda meta: (triton.cdiv(o,meta['TM'])*triton.cdiv(positions,meta['TN']), slices)
        kernel[grid](x,weight,bias if bias is not None else x,y,
                     g,b,c,h,w,o,r,s,p,q,sh,sw,ph,pw,dh,dw,bias is not None,precision,
                     MERGE_BATCH=merge_batch)
    return y


def conv2d_group_first(x, weight, bias=None, stride=1, padding=0,
                       dilation=1, precision='ieee', *, algorithm='image_tile', workspace_mb=256,
                       out=None):
    if x.ndim != 5 or not x.is_contiguous():
        raise ValueError('Expected contiguous x=[G,B,C,H,W]')
    g, b, c, h, w = x.shape
    flat_out = None
    if out is not None:
        if out.ndim != 5 or out.shape[:2] != (g, b) or not out.is_contiguous():
            raise ValueError('out must be contiguous [G,B,O,P,Q]')
        flat_out = out.view(g*b, *out.shape[2:])
    y = grouped_conv2d(x.view(g*b,c,h,w),weight,bias,stride,padding,dilation,
                       g,precision,algorithm=algorithm,workspace_mb=workspace_mb,out=flat_out)
    return y.view(g,b,*y.shape[1:]) if out is None else out


def accumulate_direct_forward(x, weight, bias, out, geometry, precision, *, algorithm):
    """Add the second ggO term using the first direct term's measured tile.

    The first term already ran the matching image/batch autotuner. Reusing
    that config avoids re-running an accumulating kernel during autotuning.
    Only the ADD_OUTPUT epilogue differs; legacy calls retain its False default.
    """
    if algorithm not in ("image_tile", "batch_tile"):
        raise ValueError("The in-place convolution sum requires a direct forward algorithm")
    g, b, c, h, w = x.shape
    _, o, _, r, s = weight.shape
    p, q = out.shape[-2:]
    merge_batch = algorithm == "batch_tile"
    tuner = _conv_batch_tile if merge_batch else _conv
    # Triton 3.1 refreshes best_config from its workload cache on every run,
    # including hits. The first term runs immediately before this helper.
    selected = tuner.best_config
    options = dict(selected.kwargs, num_warps=selected.num_warps,
                   num_stages=selected.num_stages)
    positions, slices = (b*p*q, g) if merge_batch else (p*q, g*b)
    grid = (triton.cdiv(o, options['TM']) * triton.cdiv(positions, options['TN']), slices)
    _conv_kernel[grid](x, weight, bias if bias is not None else x, out,
                       g, b, c, h, w, o, r, s, p, q, *geometry,
                       bias is not None, precision, MERGE_BATCH=merge_batch,
                       ADD_OUTPUT=True, **options)
    return out


def partial_input_workspace_bytes(x, weight, go, geometry, precision, algorithm):
    """Read the input-only provider's scratch bound without launching work."""
    sh, sw, ph, pw, dh, dw = geometry
    route = conv24.describe_route(
        x, weight, go, (sh, sw), (ph, pw), (dh, dw),
        algorithm=algorithm, tensor_core=precision != 'ieee', precision=precision,
        input_group_range=None, weight_group_range=(0, 0))
    return route.get('workspace_upper_bound_bytes')


def partial_input_gradient(x, weight, go, out, geometry, precision, algorithm):
    """Compute gI only. No weight-gradient output or contraction is requested."""
    sh, sw, ph, pw, dh, dw = geometry
    if algorithm == 'torch_input':
        # Conv24's native kernels are FP32. Retain half/bfloat16 support
        # without calling an ATen/full DBWD operator that also computes gW.
        for group in range(x.shape[0]):
            value = torch.nn.grad.conv2d_input(
                tuple(x[group].shape), weight[group], go[group],
                (sh, sw), (ph, pw), (dh, dw), groups=1)
            out[group].copy_(value)
        return out
    if algorithm not in ('implicit', 'winograd_f4'):
        raise ValueError(f'Unknown input-only Conv13 algorithm: {algorithm!r}')
    conv24.flex_conv24(
        x, weight, go, (sh, sw), (ph, pw), (dh, dw),
        algorithm=algorithm, tensor_core=precision != 'ieee', precision=precision,
        input_group_range=None, weight_group_range=(0, 0),
        out_grad_input=out, out_grad_weight=None, out_grad_bias=None)
    return out

@triton.jit
def _pack(X, A, B:tl.constexpr,C:tl.constexpr,H:tl.constexpr,W:tl.constexpr,
          R:tl.constexpr,S:tl.constexpr,P:tl.constexpr,Q:tl.constexpr,
          SH:tl.constexpr,SW:tl.constexpr,PH:tl.constexpr,PW:tl.constexpr,DH:tl.constexpr,DW:tl.constexpr, BK:tl.constexpr,BN:tl.constexpr):
    # [G, C*R*S, B*P*Q], N is the contiguous axis.
    g=tl.program_id(2)
    k=tl.program_id(0)*BK+tl.arange(0,BK)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    c=k//(R*S); r=(k//S)%R; s=k%S
    b=n//(P*Q); p=(n//Q)%P; q=n%Q
    h=p[None,:]*SH-PH+r[:,None]*DH
    w=q[None,:]*SW-PW+s[:,None]*DW
    off=(((g.to(tl.int64)*B+b[None,:])*C+c[:,None])*H+h)*W+w
    valid=(k[:,None]<C*R*S)&(n[None,:]<B*P*Q)
    v=tl.load(X+off,valid&(h>=0)&(h<H)&(w>=0)&(w<W),other=0.)
    tl.store(A+(g.to(tl.int64)*C*R*S+k[:,None])*(B*P*Q)+n[None,:],v,valid)

@triton.jit
def _gemm(WT,A,Y,Bias, B:tl.constexpr,O:tl.constexpr,K:tl.constexpr,SP:tl.constexpr,
          BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,HAS_BIAS:tl.constexpr):
    # Packed GEMM, output directly in [G,B,O,P,Q], no output transpose copy.
    g=tl.program_id(2)
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    k=tl.arange(0,BK)
    acc=tl.full((BM,BN),0.,tl.float32)
    for i in range(tl.cdiv(K,BK)):
        kk=i*BK+k
        w=tl.load(WT+(g.to(tl.int64)*O+m[:,None])*K+kk[None,:],(m[:,None]<O)&(kk[None,:]<K),other=0.)
        a=tl.load(A+(g.to(tl.int64)*K+kk[:,None])*(B*SP)+n[None,:],(kk[:,None]<K)&(n[None,:]<B*SP),other=0.)
        acc=tl.dot(w,a,acc,input_precision='ieee')
    if HAS_BIAS:
        acc+=tl.load(Bias+g*O+m,m<O,other=0.)[:,None]
    off=((g.to(tl.int64)*B+n[None,:]//SP)*O+m[:,None])*SP+n[None,:]%SP
    tl.store(Y+off,acc,(m[:,None]<O)&(n[None,:]<B*SP))

@triton.jit
def _position(X, WT, Y, Bias, B:tl.constexpr,C:tl.constexpr,O:tl.constexpr,
              H:tl.constexpr,W:tl.constexpr,R:tl.constexpr,S:tl.constexpr,P:tl.constexpr,Q:tl.constexpr,
              SH:tl.constexpr,SW:tl.constexpr,PH:tl.constexpr,PW:tl.constexpr,DH:tl.constexpr,DW:tl.constexpr, BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,
              HAS_BIAS:tl.constexpr):
    # X packed [G,H,W,B,C], weights [G,R,S,C,O].
    # One spatial position per CTA, tile across independent images and output channels.
    # Invalid filter offsets are skipped entirely, unlike padded implicit GEMM.
    g=tl.program_id(2)//(P*Q); pos=tl.program_id(2)%(P*Q)
    p=pos//Q; q=pos%Q
    b=tl.program_id(0)*BM+tl.arange(0,BM)
    o=tl.program_id(1)*BN+tl.arange(0,BN)
    k=tl.arange(0,BK)
    acc=tl.full((BM,BN),0.,tl.float32)
    for r in range(R):
        h=p*SH-PH+r*DH
        for s in range(S):
            w=q*SW-PW+s*DW
            if (h>=0)&(h<H)&(w>=0)&(w<W):
                for i in range(tl.cdiv(C,BK)):
                    c=i*BK+k
                    a=tl.load(X+((((g.to(tl.int64)*H+h)*W+w)*B+b[:,None])*C+c[None,:]),(b[:,None]<B)&(c[None,:]<C),other=0.)
                    v=tl.load(WT+((((g.to(tl.int64)*R+r)*S+s)*C+c[:,None])*O+o[None,:]),(c[:,None]<C)&(o[None,:]<O),other=0.)
                    acc=tl.dot(a,v,acc,input_precision='ieee')
    if HAS_BIAS:
        acc+=tl.load(Bias+g*O+o,o<O,other=0.)[None,:]
    tl.store(Y+((g.to(tl.int64)*B+b[:,None])*O+o[None,:])*(P*Q)+pos,acc,(b[:,None]<B)&(o[None,:]<O))


def _new_forward(x,w,bias,dims,spatial,method,workspace_mb,*,out=None):
    g,b,c,o,h,ww,r,s,p,q=dims
    sh,sw,ph,pw,dh,dw=spatial
    k=c*r*s
    if workspace_mb<=0: raise ValueError('workspace_mb must be positive')
    cap=int(workspace_mb*1024**2)
    if method.startswith('packed'):
        per_image=k*p*q*4
        if per_image>cap: raise ValueError('single-image packing exceeds workspace cap')
        bg=min(b,max(1,cap//per_image)); gg=max(1,min(g,cap//(bg*per_image)))
        # CUDA grid.y limit for pack/gemm; further bound chunk length.
        bg=min(bg,max(1,(65535*64)//(p*q)))
    else:
        per_group=(b*c*h*ww+o*k)*4
        if per_group>cap: raise ValueError('single-group position packing exceeds workspace cap')
        bg=b; gg=max(1,min(g,cap//per_group,65535//(p*q)))
    x=x.view(g,b,c,h,ww)
    with torch.cuda.device(x.device):
        result = x.new_empty((g, b, o, p, q)) if out is None else out.view(g, b, o, p, q)
        for gs in range(0,g,gg):
            ge=min(gs+gg,g); gc=ge-gs
            wc=w[gs:ge]; bc=None if bias is None else bias[gs:ge]
            for bs in range(0,b,bg):
                be=min(bs+bg,b); nb=be-bs
                xc=x[gs:ge,bs:be].contiguous()
                yc=result[gs:ge] if nb==b else torch.empty((gc,nb,o,p,q),device=x.device,dtype=x.dtype)
                dummy=wc if bc is None else bc
                if method.startswith('packed'):
                    a=torch.empty((gc,k,nb*p*q),device=x.device,dtype=x.dtype)
                    _pack[(triton.cdiv(k,16),triton.cdiv(nb*p*q,64),gc)](xc,a,nb,c,h,ww,r,s,p,q,sh,sw,ph,pw,dh,dw,16,64,num_warps=4)
                    if method=='packed_bmm':
                        z=torch.bmm(wc.view(gc,o,k),a)
                        if bc is not None: z.add_(bc[:,:,None])
                        yc.copy_(z.view(gc,o,nb,p,q).permute(0,2,1,3,4))
                        del z
                    else:
                        m=32 if method=='packed_gemm32' else 64
                        _gemm[(triton.cdiv(o,m),triton.cdiv(nb*p*q,64),gc)](wc,a,yc,dummy,nb,o,k,p*q,m,64,32,bc is not None,num_warps=4,num_stages=3)
                    del a
                else:
                    xp=xc.permute(0,3,4,1,2).contiguous()
                    wp=wc.permute(0,3,4,2,1).contiguous()
                    bm=16 if method=='position16' else 32
                    _position[(triton.cdiv(nb,bm),triton.cdiv(o,64),gc*p*q)](xp,wp,yc,dummy,nb,c,o,h,ww,r,s,p,q,sh,sw,ph,pw,dh,dw,bm,64,32,bc is not None,num_warps=4,num_stages=2)
                    del xp,wp
                if nb!=b: result[gs:ge,bs:be].copy_(yc)
                del xc,yc
    return result.view(g*b,o,p,q)


# Winograd transforms and forward GEMMs.


@triton.jit
def _winograd_mm_tile(U, V, U2, V2, M, tile, group, plane,
                      G: tl.constexpr, C: tl.constexpr, O: tl.constexpr,
                      NT: tl.constexpr, PLANES: tl.constexpr, PREC: tl.constexpr,
                      TWO: tl.constexpr, ADD: tl.constexpr,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    zg = plane * G + group
    nn: tl.constexpr = (NT + BN - 1) // BN
    if PLANES == 16:
        nm: tl.constexpr = (O + BM - 1) // BM
        first = tile // (4 * nn) * 4
        count = tl.minimum(nm - first, 4)
        mi, ni = first + tile % (4 * nn) % count, tile % (4 * nn) // count
    else:
        mi, ni = tile // nn, tile % nn
    oc = mi * BM + tl.arange(0, BM)
    n = ni * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    if TWO:
        acc2 = tl.zeros((BM, BN), tl.float32)
    for block in range(tl.cdiv(C, BK)):
        ci = block * BK + k
        u = (zg * O + oc[:, None]) * C + ci[None, :]
        v = (zg * C + ci[:, None]) * NT + n[None, :]
        um = (oc[:, None] < O) & (ci[None, :] < C)
        vm = (ci[:, None] < C) & (n[None, :] < NT)
        acc = tl.dot(tl.load(U + u, um, 0.), tl.load(V + v, vm, 0.),
                     acc, input_precision=PREC)
        if TWO:
            acc2 = tl.dot(tl.load(U2 + u, um, 0.), tl.load(V2 + v, vm, 0.),
                          acc2, input_precision=PREC)
    if TWO:
        acc = acc + acc2
    dst = M + (zg * O + oc[:, None]) * NT + n[None, :]
    valid = (oc[:, None] < O) & (n[None, :] < NT)
    if ADD:
        acc = tl.load(dst, valid, 0.) + acc
    tl.store(dst, acc, valid)


@triton.jit
def _pack_f2_inputs(XF, AI, X, VF, VI, VX, start, G: tl.constexpr, B: tl.constexpr,
                    C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                    NT: tl.constexpr, BLOCK: tl.constexpr):
    job = tl.program_id(2)
    if job == 0:
        _pack_tiles_all(XF, VF, start, G, B, C, H, W, H, W, 1, 1, NT, False, BLOCK)
    elif job == 1:
        _pack_tiles_all(AI, VI, start, G, B, C, H, W, H, W, 1, 1, NT, False, BLOCK)
    else:
        _pack_tiles_all(X, VX, start, G, B, C, H, W, H, W, 1, 1, NT, False, BLOCK)


@triton.jit
def _pack_f4_inputs(XF, AI, X, VF, VI, VX, start, G: tl.constexpr, B: tl.constexpr,
                    C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                    NT: tl.constexpr, BLOCK: tl.constexpr, ROUND_DBWD: tl.constexpr = False):
    job = tl.program_id(2)
    if job == 0:
        _f4_pack_x(XF, XF, VF, VF, start, G, B, C, H, W, NT, False, BLOCK)
    elif job == 1:
        _f4_pack_x(AI, AI, VI, VI, start, G, B, C, H, W, NT, ROUND_DBWD, BLOCK)
    else:
        _f4_pack_x(X, X, VX, VX, start, G, B, C, H, W, NT, ROUND_DBWD, BLOCK)


@triton.jit
def _paired_f2_output(MF, M, BF, BD, YF, Y, start, G: tl.constexpr, B: tl.constexpr,
                      O: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                      NT: tl.constexpr, HF: tl.constexpr, HD: tl.constexpr,
                      BLOCK: tl.constexpr):
    if tl.program_id(1) == 0:
        _win_out(MF, BF, YF, start, G, B, O, H, W, NT, HF, BLOCK)
    else:
        _win_out(M, BD, Y, start, G, B, O, H, W, NT, HD, BLOCK)


@triton.jit
def _paired_f4_output(MF, M, BF, BD, YF, Y, start, G: tl.constexpr, B: tl.constexpr,
                      O: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                      NT: tl.constexpr, HF: tl.constexpr, HD: tl.constexpr,
                      BLOCK: tl.constexpr):
    if tl.program_id(2) == 0:
        _f4_spatial_out(MF, BF, YF, start, G, B, O, H, W, NT, HF, BLOCK)
    else:
        _f4_spatial_out(M, BD, Y, start, G, B, O, H, W, NT, HD, BLOCK)


@triton.autotune(
    configs=[triton.Config({"BM": m, "BN": n, "BK": 32}, num_warps=4, num_stages=2)
             for m, n in ((32, 64), (32, 128), (64, 32), (64, 64))],
    key=["G", "C", "O", "NT", "PLANES", "PREC"],
)
@triton.jit
def _standalone_winograd_mm(U, V, M, G: tl.constexpr, C: tl.constexpr,
                           O: tl.constexpr, NT: tl.constexpr, PLANES: tl.constexpr,
                           PREC: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                           BK: tl.constexpr):
    _winograd_mm_tile(U, V, U, V, M, tl.program_id(0), tl.program_id(1), tl.program_id(2),
                      G, C, O, NT, PLANES, PREC, False, False, BM, BN, BK)


def _standalone_winograd_blocking(g, c, o, total, planes, workspace_mb):
    """Choose group and spatial tiles under the standalone FWD workspace cap."""
    budget = min(int(workspace_mb * 1024**2), (2**30 - 1) * 4)
    fixed = planes * o * c * 4
    per_tile = planes * (c + o) * 4
    group_limit = min(g, 65535, budget // (fixed + 32 * per_tile))
    if group_limit == 0:
        raise ValueError("workspace cannot fit 32 standalone Winograd tiles")
    choices = []
    for groups in range(1, group_limit + 1):
        cap = (budget // groups - fixed) // per_tile // 32 * 32
        chunks = triton.cdiv(total, cap)
        cap = triton.cdiv(triton.cdiv(total, chunks), 32) * 32
        choices.append((triton.cdiv(g, groups) * chunks, chunks, -groups, cap))
    _, _, neg_groups, cap = min(choices)
    return -neg_groups, cap


def winograd_forward(x, weight, bias, *, tile, precision, workspace_mb, out=None):
    """Standalone 3x3/s1/p1 FWD using the same transforms as paired FWD."""
    g, b, c, h, w = x.shape
    o = weight.shape[1]
    shape = (g, b, o, h, w)
    if out is not None and (out.shape != shape or out.device != x.device or out.dtype != x.dtype
                            or not out.is_contiguous()):
        raise ValueError("out must be contiguous [G,B,O,H,W] on the input device and dtype")
    planes = (tile + 2) ** 2
    total = b * triton.cdiv(h, tile) * triton.cdiv(w, tile)
    groups, cap = _standalone_winograd_blocking(g, c, o, total, planes, workspace_mb)
    if out is None:
        out = x.new_empty(shape)
    packed_weight = x.new_empty((planes, groups, o, c))
    packed_input = x.new_empty((planes, groups, c, cap))
    transformed = x.new_empty((planes, groups, o, cap))
    for base in range(0, g, groups):
        part = slice(base, min(g, base + groups))
        active = part.stop - base
        xp, wp, yp = x[part], weight[part], out[part]
        bp = bias[part] if bias is not None else xp
        if tile == 2:
            dbwd._win_weight_all14[(triton.cdiv(o * c, 128), active, 1)](
                wp, wp, packed_weight, packed_weight, active, c, o, False, 128)
        else:
            dbwd._f4_pack_weight[(triton.cdiv(o * c, 128), active, 1)](
                wp, wp, packed_weight, packed_weight, active, c, o, False, False, 128,
                num_warps=4)
        for start, nt in dbwd._tile_chunks13(total, cap):
            if tile == 2:
                _pack_tiles_all[(triton.cdiv(c * nt, 128), active)](
                    xp, packed_input, start, active, b, c, h, w, h, w, 1, 1, nt, False, 128)
            else:
                _f4_pack_x[(triton.cdiv(c * nt, 64), active)](
                    xp, xp, packed_input, packed_input, start, active, b, c, h, w,
                    nt, False, 64, num_warps=2)
            _standalone_winograd_mm[
                lambda meta: (triton.cdiv(o, meta["BM"]) * triton.cdiv(nt, meta["BN"]),
                              active, planes)
            ](packed_weight, packed_input, transformed, active, c, o, nt, planes, precision)
            if tile == 2:
                _win_out[(triton.cdiv(active * o * nt, 128),)](
                    transformed, bp, yp, start, active, b, o, h, w, nt, bias is not None, 128)
            else:
                _f4_spatial_out[(triton.cdiv(o * nt, 64), active)](
                    transformed, bp, yp, start, active, b, o, h, w, nt, bias is not None,
                    64, num_warps=2)
    return out


# Stride-2 forward kernels.


@triton.jit
def _first_conv(Wt, V, X, Bias, Y, start,
                B: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                O: tl.constexpr, P: tl.constexpr, Q: tl.constexpr, NT: tl.constexpr,
                DIRECT: tl.constexpr, HB: tl.constexpr, PREC: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tile, g = tl.program_id(0), tl.program_id(1)
    nn: tl.constexpr = (NT + BN - 1) // BN
    nm: tl.constexpr = (O + BM - 1) // BM
    first = tile // (4 * nn) * 4
    count = tl.minimum(nm - first, 4)
    oc = (first + tile % (4 * nn) % count) * BM + tl.arange(0, BM)
    n = (tile % (4 * nn) // count) * BN + tl.arange(0, BN)
    t = start + n
    batch, pos = t // (P * Q), t % (P * Q)
    valid = (n < NT) & (batch < B)
    acc = tl.zeros((BM, BN), tl.float32)
    for kb in range(tl.cdiv(C * 9, BK)):
        k = kb * BK + tl.arange(0, BK)
        wo = (g * O + oc[:, None]) * C * 9 + k[None, :]
        a = tl.load(Wt + wo, (oc[:, None] < O) & (k[None, :] < C * 9), 0)
        if DIRECT:
            iy = pos[None, :] // Q * 2 - 1 + (k[:, None] // 3) % 3
            ix = pos[None, :] % Q * 2 - 1 + k[:, None] % 3
            xo = ((g * B + batch[None, :]) * C + k[:, None] // 9) * H * W
            mask = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
            v = tl.load(X + xo + iy * W + ix,
                        mask & (k[:, None] < C * 9) & valid[None, :], 0)
        else:
            vo = (g * C * 9 + k[:, None]) * NT + n[None, :]
            v = tl.load(V + vo, (k[:, None] < C * 9) & (n[None, :] < NT), 0)
        acc = _dbwd_dot(a, v, acc, PREC)
    if HB:
        acc += tl.load(Bias + g * O + oc, oc < O, 0)[:, None]
    yo = ((g * B + batch[None, :]) * O + oc[:, None]) * P * Q + pos[None, :]
    tl.store(Y + yo, acc, (oc[:, None] < O) & valid[None, :])


@triton.jit
def _onebuf_first_mm(WF, VF, XF, BF, YF, Wt, V, Y, start,
                     G: tl.constexpr, B: tl.constexpr, C: tl.constexpr,
                     H: tl.constexpr, W: tl.constexpr, O: tl.constexpr,
                     P: tl.constexpr, Q: tl.constexpr, NT: tl.constexpr,
                     PAIRED: tl.constexpr, DIRECT: tl.constexpr,
                     HB: tl.constexpr, PREC: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    if PAIRED:
        if tl.program_id(2) == 0:
            _first_conv(Wt, V, XF, BF, Y, start, B, C, H, W, O, P, Q, NT,
                        False, False, PREC, BM, BN, BK)
        else:
            _first_conv(WF, VF, XF, BF, YF, start, B, C, H, W, O, P, Q, NT,
                        DIRECT, HB, PREC, BM, BN, BK)
    else:
        _first_conv(WF, VF, XF, BF, YF, start, B, C, H, W, O, P, Q, NT,
                    DIRECT, HB, PREC, BM, BN, BK)


_first_mm = triton.autotune(
    configs=dbwd._mm7_configs(),
    key=["G", "B", "C", "H", "W", "O", "P", "Q", "NT", "PAIRED", "DIRECT", "HB", "PREC"],
)(_onebuf_first_mm)


def _mm_grid(o, nt, groups, jobs=1):
    return lambda meta: (triton.cdiv(o, meta["BM"]) * triton.cdiv(nt, meta["BN"]), groups, jobs)


def packed_stride2_forward(x, weight, bias, *, precision, workspace_mb, out=None):
    """Standalone packed-GEMM FWD for 3x3/s2/p1/d1."""
    g, b, c, h, w = x.shape
    o = weight.shape[1]
    p, q = triton.cdiv(h, 2), triton.cdiv(w, 2)
    shape = (g, b, o, p, q)
    if out is not None and (out.shape != shape or out.device != x.device or out.dtype != x.dtype
                            or not out.is_contiguous()):
        raise ValueError("out must be contiguous [G,B,O,P,Q] on the input device and dtype")
    total = b * p * q
    budget = min(int(workspace_mb * 1024**2), (2**30 - 1) * 4)
    choices = []
    for groups in range(1, min(g, 65535, budget // (c * 9 * 4 * 32)) + 1):
        cap = budget // (groups * c * 9 * 4) // 32 * 32
        chunks = triton.cdiv(total, cap)
        nt = triton.cdiv(triton.cdiv(total, chunks), 32) * 32
        choices.append((triton.cdiv(g, groups) * chunks, chunks, -groups, nt))
    if not choices:
        raise ValueError("workspace cannot fit 32 standalone stride-2 columns")
    _, _, neg_groups, nt = min(choices)
    groups = -neg_groups
    packed = x.new_empty((groups, c * 9, nt))
    y = x.new_empty(shape) if out is None else out
    for base in range(0, g, groups):
        part = slice(base, min(g, base + groups))
        active = part.stop - base
        xp, wp, yp = x[part], weight[part], y[part]
        bp = bias[part] if bias is not None else xp
        for start in range(0, total, nt):
            cols = min(nt, triton.cdiv(total - start, 32) * 32)
            dbwd._ggo_pack14[(triton.cdiv(c * 9 * cols, 256), active)](
                xp, xp, packed, packed, start, active, b, c, h, w, p, q,
                1, 1, cols, False, True, 256)
            _first_mm[_mm_grid(o, cols, active)](
                wp, packed, xp, bp, yp, wp, packed, yp, start, active, b, c, h, w, o,
                p, q, cols, False, False, bias is not None, precision)
    return y


# Paired GEMMs reuse the native DBWD tile functions.


_f2_dbwd_mm = dbwd._packed_dual8.fn
_f4_dbwd_mm = dbwd._f4_spatial_mm
_onebuf30_dbwd_mm = dbwd._ggo_onebuf_mm30.fn
_onebuf32_dbwd_mm = dbwd._ggo_onebuf_mm32.fn


@triton.jit
def _joined_winograd_mm(U, V, U2, V2, M, UF, VF, MF,
                       G: tl.constexpr, C: tl.constexpr, O: tl.constexpr,
                       NT: tl.constexpr, FNT: tl.constexpr,
                       PLANES: tl.constexpr, FPLANES: tl.constexpr,
                       PREC: tl.constexpr, FPREC: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    plane = tl.program_id(2)
    if plane < PLANES:
        if tl.program_id(0) < tl.cdiv(O, BM) * tl.cdiv(NT, BN):
            if PLANES == 16:
                _f2_dbwd_mm(U, V, U2, V2, M, G, C, O, NT, PREC, BM, BN, BK)
            else:
                _f4_dbwd_mm(U, V, U2, V2, M, G, C, O, NT, True, PREC, BM, BN, BK)
    else:
        if tl.program_id(0) < tl.cdiv(O, BM) * tl.cdiv(FNT, BN):
            _winograd_mm_tile(UF, VF, UF, VF, MF, tl.program_id(0), tl.program_id(1),
                              plane - PLANES, G, C, O, FNT, FPLANES, FPREC,
                              False, False, BM, BN, BK)


@triton.jit
def _joined_onebuf_mm(Wt, V, Bias, Y, WF, VF, XF, BF, YF, start,
                     G: tl.constexpr, B: tl.constexpr, C: tl.constexpr,
                     H: tl.constexpr, W: tl.constexpr, O: tl.constexpr,
                     P: tl.constexpr, Q: tl.constexpr, NT: tl.constexpr,
                     SPLIT_GW: tl.constexpr, HB: tl.constexpr, ROUND: tl.constexpr,
                     DIRECT: tl.constexpr, FHB: tl.constexpr,
                     PREC: tl.constexpr, FPREC: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    if tl.program_id(2) == 0:
        if SPLIT_GW:
            _onebuf32_dbwd_mm(Wt, V, Bias, Y, start, G, B, C, O, P, Q, NT,
                             False, HB, PREC, BM, BN, BK)
        else:
            _onebuf30_dbwd_mm(Wt, V, Bias, Y, start, G, B, C, O, P, Q, NT,
                             False, HB, PREC, ROUND, BM, BN, BK)
    else:
        _first_conv(WF, VF, XF, BF, YF, start, B, C, H, W, O, P, Q, NT,
                    DIRECT, FHB, FPREC, BM, BN, BK)


@dataclass(frozen=True)
class OriginalPlan:
    route: str
    driver: str
    gemm: str
    shapes: tuple
    groups: int
    width: int
    total: int
    split_k: int
    scratch_bytes: int

    @property
    def chunks(self):
        return triton.cdiv(self.total, self.width)

    @property
    def planes(self):
        if self.gemm == "_packed_dual8":
            return 16
        return 36 if self.gemm == "_f4_spatial_mm" else 1


@dataclass(frozen=True)
class ForwardPlan:
    algorithm: str
    tile: int
    width: int
    total: int
    scratch_bytes: int
    groups: int
    mode: str

    @property
    def chunks(self):
        return triton.cdiv(self.total, self.width)


def original_plan(signature, route):
    """Read ggO's exact blocking from the original DBWD planner."""
    g, b, c, h, w, o, r, s, p, q = signature.shape
    budget = signature.workspace_bytes
    dims = (g, b, c, o, h, w, p, q, r, s, *signature.convolution)
    shape = (g, b, c, h, w, o, p, q)
    if route in ("winograd_exact", "winograd_weight"):
        plan = dbwd.winograd_plan(*dims, torch.float32, budget, route)
        if plan.get("version") != 10 or not plan.get("exact_chunks") or not plan["joint_nt"]:
            raise ValueError("the selected DBWD has no joint F2 ggO GEMM with aligned chunks")
        return OriginalPlan(route, "_joint10", "_packed_dual8", shape,
                            plan["joint_groups"], plan["joint_nt"],
                            b * triton.cdiv(p, 2) * triton.cdiv(q, 2),
                            plan["gW_split"], plan["scratch_bytes"])
    if route in ("winograd_f4_tc", "winograd_f4_wide", "winograd_f4_large_batch"):
        total = b * triton.cdiv(p, 4) * triton.cdiv(q, 4)
        native = (dbwd._f4_large_batch_plan(signature, expanded=route == "winograd_f4_wide")
                  if route != "winograd_f4_tc" else None)
        if native is not None:
            return OriginalPlan(route, "_f4_large_batch", "_f4_spatial_mm", shape,
                                native["groups"], native["tiles"], total, native["split_k"],
                                native["workspace_bytes"])
        if route == "winograd_f4_large_batch":
            raise ValueError("the selected DBWD has no streamed F4 plan")
        separate_gw = route == "winograd_f4_wide"
        if separate_gw:
            budget = min(budget, 128 * 1024**2)
        groups, width, split, scratch = dbwd._f4_schedule(
            g, total, c, o, 2, not separate_gw, budget, signature.split_k)
        if separate_gw:
            _, _, split, _ = dbwd._f4_schedule(g, total, c, o, 0, True, budget, signature.split_k)
        return OriginalPlan(route, "_f4_run_pass", "_f4_spatial_mm", shape,
                            groups, width, total, split, scratch)
    if not route.startswith("stride2_"):
        raise ValueError("the selected DBWD has no supported GEMM insertion point")
    plan = dbwd.winograd_plan(*dims, torch.float32, budget, route)
    if plan.get("joint_split_gw32"):
        return OriginalPlan(route, "_joint_split_gw32", "_ggo_onebuf_mm32", shape,
                            plan["split_gw_groups32"], plan["split_gw_nt32"], b * p * q,
                            plan["gw_split32"], plan["split_gw_scratch32"])
    if plan.get("joint_onebuf30"):
        return OriginalPlan(route, "_joint_onebuf30", "_ggo_onebuf_mm30", shape,
                            plan["onebuf_groups30"], plan["onebuf_nt30"], b * p * q,
                            1, plan["onebuf_scratch30"])
    raise ValueError("the selected stride-2 DBWD has no enabled one-buffer ggO GEMM")


def forward_plan(plan, algorithm, workspace_mb, *, mode="aligned"):
    """Size the FWD buffers to match the original DBWD group and tile chunks."""
    _, _, c, _, _, o, _, _ = plan.shapes
    groups, width = plan.groups, plan.width
    if plan.planes == 1:
        if mode != "aligned" or algorithm not in ("direct_fwd", "packed_stride2"):
            raise ValueError("one-buffer DBWD requires direct or packed stride-2 FWD")
        tile = 0
        scratch = 0 if algorithm == "direct_fwd" else groups * c * 9 * width * 4
    else:
        tile = {"standalone_f2": 2, "standalone_f4": 4}.get(algorithm)
        if tile is None or (tile + 2) ** 2 != plan.planes or mode not in ("aligned", "transform"):
            raise ValueError("paired Winograd FWD must match the DBWD tile")
        scratch = groups * plan.planes * (c * o + width * (c + o)) * 4
    if scratch > workspace_mb * 1024**2 or scratch >= 2**32:
        raise ValueError(f"FWD needs {scratch} bytes with the original DBWD plan")
    return ForwardPlan(algorithm, tile, width, plan.total, scratch, groups, mode)


def alternate_f4_plan(native, budget):
    """Try another number of groups per wave under the native DBWD workspace cap."""
    g, _, c, _, _, o, _, _ = native.shapes
    budget = min(budget, 128 * 1024**2)
    plane_bytes = 36 * 4
    per_tile = plane_bytes * (2 * c + o)
    variants = []
    for groups in (2 * native.groups, native.groups // 2):
        if not 1 <= groups <= g:
            continue
        for streamed in (False, True):
            fixed = plane_bytes * c * o * (3 + native.split_k * (1 + streamed))
            capacity = (budget // groups - fixed) // per_tile // 32 * 32
            if capacity < 32:
                continue
            chunks = triton.cdiv(native.total, capacity)
            if streamed != (chunks > 1):
                continue
            # Keep the last chunk reasonably close to the other chunks.
            width = triton.cdiv(triton.cdiv(native.total, chunks), 32) * 32
            scratch = groups * (fixed + width * per_tile)
            waves = triton.cdiv(g, groups)
            score = (waves * chunks, -groups, chunks)
            variants.append((score, replace(native, groups=groups, width=width, scratch_bytes=scratch)))
    return min(variants, key=lambda item: item[0])[1] if variants else None


def _with_launch_override(function, **overrides):
    # Scoped to this call. The serial baseline and the original module retain
    # the same functions and kernels even when a paired call raises.
    if not isinstance(function, FunctionType):
        raise TypeError("The selected DBWD driver must expose a Python function for scoped launch overrides")
    runner = FunctionType(function.__code__, {**function.__globals__, **overrides},
                          function.__name__, function.__defaults__, function.__closure__)
    runner.__kwdefaults__ = function.__kwdefaults__
    return runner


def _check_destination(destination, source, name):
    """Basic output validation; the public wrapper checks range aliasing too."""
    if destination is None:
        return
    if source is None:
        raise ValueError(f"{name} requires its corresponding source tensor")
    if (tuple(destination.shape) != tuple(source.shape)
            or destination.dtype != source.dtype or destination.device != source.device
            or not destination.is_contiguous()):
        raise ValueError(f"{name} must be contiguous with shape/device/dtype matching its source")


def _same_output_view(left, right):
    return (left is right or
            (left.device == right.device and left.dtype == right.dtype
             and left.data_ptr() == right.data_ptr()
             and tuple(left.shape) == tuple(right.shape)
             and tuple(left.stride()) == tuple(right.stride())))


def _finish_destination(value, destination, name):
    if destination is None:
        return value
    if value is None:
        # Missing optional derivative terms must erase stale persistent data.
        destination.zero_()
    else:
        if (tuple(value.shape) != tuple(destination.shape)
                or value.dtype != destination.dtype or value.device != destination.device):
            raise RuntimeError(f"Native DBWD returned an incompatible {name} tensor")
        if not _same_output_view(value, destination):
            # A few original routes (e.g. cuDNN stem gI, F4 bias-only ggO)
            # construct their output without empty_like. Preserve correctness
            # for these routes while making the remaining copy explicit here.
            destination.copy_(value)
    return destination


def finish_dbwd_outputs(ggO, gI, gW, *, out_ggO, out_gI=None, out_gW=None):
    """Bind native results to caller outputs, zeroing absent optional terms.

    Ordinary 3x3 and F4 routes are redirected before launch and arrive here as
    the exact destinations. Legacy routes that allocate differently require
    an explicit result copy. A destination omitted by the caller preserves
    the original return value, including None.
    """
    return (_finish_destination(ggO, out_ggO, "ggO"),
            _finish_destination(gI, out_gI, "gI"),
            _finish_destination(gW, out_gW, "gW"))


class _GgODestination:
    """Redirect native output allocations in call-local function globals.

    The historical name is retained for compatibility. Each supplied role is
    consumed at most once and matched by source object identity, never merely
    shape. Unrecognized allocation forms remain ordinary allocations and are
    handled by finish_dbwd_outputs. No torch/dbwd module global is mutated.
    """

    def __init__(self, grad_output, destination, *, input=None, weight=None,
                 out_gI=None, out_gW=None):
        self.grad_output = grad_output
        self.destination = destination
        self._bindings = []
        for source, target, name in ((grad_output, destination, "out_ggO"),
                                     (input, out_gI, "out_gI"),
                                     (weight, out_gW, "out_gW")):
            if target is None:
                continue
            _check_destination(target, source, name)
            if any(source is entry[0] for entry in self._bindings):
                raise ValueError("Distinct DBWD output roles require distinct source Tensor objects")
            self._bindings.append([source, target, name])

    def _take(self, source, args, kwargs):
        # The native drivers currently request exactly empty_like(source) or
        # zeros_like(source). Other dtype/layout requests must not be hijacked.
        if args or kwargs:
            return None
        for entry in self._bindings:
            if source is entry[0] and entry[1] is not None:
                destination, entry[1] = entry[1], None
                if entry[2] == "out_ggO":
                    self.destination = None
                return destination
        return None

    def empty_like(self, source, *args, **kwargs):
        destination = self._take(source, args, kwargs)
        return destination if destination is not None else torch.empty_like(source, *args, **kwargs)

    def zeros_like(self, source, *args, **kwargs):
        destination = self._take(source, args, kwargs)
        if destination is not None:
            destination.zero_()
            return destination
        return torch.zeros_like(source, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(torch, name)


class _LaunchOverride:
    def __init__(self, launch):
        self.launch = launch

    def __getitem__(self, grid):
        return partial(self.launch, grid)


class _ForwardAtGemm:
    def __init__(self, plan, fwd, x, weight, bias, out, precision, configs):
        self.plan, self.fwd = plan, fwd
        self.x, self.weight, self.bias, self.out = x, weight, bias, out
        self.precision, self.configs = precision, configs
        self.native = getattr(dbwd, plan.gemm)
        _, _, c, _, _, o, _, _ = plan.shapes
        if fwd.tile:
            planes = (fwd.tile + 2) ** 2
            self.u = x.new_empty((planes, fwd.groups, o, c))
            self.v = x.new_empty((planes, fwd.groups, c, fwd.width))
            self.m = x.new_empty((planes, fwd.groups, o, fwd.width))
        elif fwd.scratch_bytes:
            self.v = x.new_empty((fwd.groups, c * 9, fwd.width))
        self.base, self.index = 0, 0
        self.output_job = None

    def __getitem__(self, grid):
        if self.plan.planes == 1:
            return partial(self._onebuf, grid)
        return partial(self._winograd, grid)

    def transform_overrides(self):
        if self.fwd.mode != "transform":
            return {}
        if self.fwd.tile == 2:
            return {"_pack_pair9": _LaunchOverride(self._pack_joint_f2),
                    "_win_out": _LaunchOverride(self._finish_joint)}
        return {"_f4_pack_x": _LaunchOverride(self._pack_joint_f4),
                "_f4_spatial_out": _LaunchOverride(self._finish_joint)}

    def _slice(self, groups, width):
        g = self.plan.shapes[0]
        expected_groups = min(self.plan.groups, g - self.base)
        remaining = self.plan.total - self.index * self.plan.width
        expected_width = min(self.plan.width, triton.cdiv(remaining, 32) * 32)
        if expected_groups <= 0 or groups != expected_groups or width != expected_width:
            raise RuntimeError("the original ggO launch disagrees with the supplied DBWD plan")
        part = slice(self.base, self.base + groups)
        index = self.index
        self.index += 1
        if self.index == self.plan.chunks:
            self.base += groups
            self.index = 0
        return part, index

    def _config(self, grid, args, key):
        config = self.configs.get(key)
        if config is None:
            # Seed from the original autotuner exactly once per launch shape.
            # This happens during verification/warmup, outside the timed rounds.
            self.native[grid](*args)
            best = self.native.best_config
            config = dict(best.kwargs, num_warps=best.num_warps, num_stages=best.num_stages)
            self.configs[key] = config
        return config

    def _winograd(self, grid, *args, **kwargs):
        planes = self.plan.planes
        u, v, u2, v2, m, groups, c, o, width = args[:9]
        if planes == 36:
            two, prec, bm, bn, bk = args[9:]
            if not two:
                # The streamed F4 driver also uses this kernel for gI.
                return self.native[grid](*args, **kwargs)
            config = dict(BM=bm, BN=bn, BK=bk, **kwargs)
            native_grid = grid
        else:
            (prec,) = args[9:]
            config = self._config(grid, args, (groups, c, o, width, prec))
            native_grid = grid(config)

        part, index = self._slice(groups, width)
        start = index * self.plan.width
        if self.fwd.mode == "aligned":
            self._pack_winograd(part, index, groups, start, width)
        fwd_blocks = triton.cdiv(o, config["BM"]) * triton.cdiv(width, config["BN"])
        _joined_winograd_mm[(max(native_grid[0], fwd_blocks), groups, 2 * planes)](
            u, v, u2, v2, m, self.u, self.v, self.m, groups, c, o, width, width,
            planes, planes, prec, self.precision, **config)
        if self.fwd.mode == "transform":
            self.output_job = (part, start, width)
        else:
            self._finish_winograd(part, groups, start, width)

    def _pack_winograd_weight(self, part, groups):
        _, _, c, _, _, o, _, _ = self.plan.shapes
        wp = self.weight[part]
        grid = (triton.cdiv(o * c, 128), groups, 1)
        if self.fwd.tile == 2:
            dbwd._win_weight_all14[grid](wp, wp, self.u, self.u, groups, c, o, False, 128)
        else:
            dbwd._f4_pack_weight[grid](wp, wp, self.u, self.u, groups, c, o, False, False, 128,
                                       num_warps=4)

    def _pack_winograd(self, part, index, groups, start, nt):
        _, b, c, h, w, _, _, _ = self.plan.shapes
        xp = self.x[part]
        if index == 0:
            self._pack_winograd_weight(part, groups)
        if self.fwd.tile == 2:
            dbwd._pack_tiles_all[(triton.cdiv(c * nt, 128), groups)](
                xp, self.v, start, groups, b, c, h, w, h, w, 1, 1, nt, False, 128)
        else:
            dbwd._f4_pack_x[(triton.cdiv(c * nt, 64), groups)](
                xp, xp, self.v, self.v, start, groups, b, c, h, w, nt, False, 64, num_warps=2)

    def _pack_joint_f2(self, grid, x, ggi, vx, vi, start, groups, b, c, h, w, p, q, ph, pw, nt):
        part = slice(self.base, self.base + groups)
        if start == 0:
            self._pack_winograd_weight(part, groups)
        _pack_f2_inputs[(*grid[:2], 3)](
            self.x[part], ggi, x, self.v, vi, vx, start, groups, b, c, h, w, nt, 128)

    def _pack_joint_f4(self, grid, x, x2, v, v2, start, groups, b, c, h, w, nt,
                       rounded, block, *extra, **kwargs):
        if len(grid) != 3 or grid[2] != 2:
            # The gI/gO transform uses its native launch and optional gW output.
            return dbwd._f4_pack_x[grid](x, x2, v, v2, start, groups, b, c, h, w, nt,
                                         rounded, block, *extra, **kwargs)
        part = slice(self.base, self.base + groups)
        if start == 0:
            self._pack_winograd_weight(part, groups)
        _pack_f4_inputs[(*grid[:2], 3)](
            self.x[part], x, x2, self.v, v, v2, start, groups, b, c, h, w, nt,
            block, rounded, **kwargs)

    def _finish_joint(self, grid, m, bias, out, start, groups, b, o, h, w, nt, hb, block, **kwargs):
        if self.output_job is None:
            native = dbwd._win_out if self.fwd.tile == 2 else dbwd._f4_spatial_out
            return native[grid](m, bias, out, start, groups, b, o, h, w, nt, hb, block, **kwargs)
        part, fstart, fnt = self.output_job
        if (start, nt, groups) != (fstart, fnt, part.stop - part.start):
            raise RuntimeError("the original ggO output disagrees with the joint transform plan")
        self.output_job = None
        bf = self.bias[part] if self.bias is not None else self.x
        kernel = _paired_f2_output if self.fwd.tile == 2 else _paired_f4_output
        kernel[(*grid, 2)](self.m, m, bf, bias, self.out[part], out, start, groups, b, o, h, w, nt,
                           self.bias is not None, hb, block, **kwargs)

    def _finish_winograd(self, part, groups, start, nt):
        _, b, _, h, w, o, _, _ = self.plan.shapes
        bias = self.bias[part] if self.bias is not None else self.x
        dst = self.out[part]
        if self.fwd.tile == 2:
            dbwd._win_out[(triton.cdiv(groups * o * nt, 128),)](
                self.m, bias, dst, start, groups, b, o, h, w, nt, self.bias is not None, 128)
        else:
            dbwd._f4_spatial_out[(triton.cdiv(o * nt, 64), groups)](
                self.m, bias, dst, start, groups, b, o, h, w, nt, self.bias is not None, 64, num_warps=2)

    def _onebuf(self, grid, *args):
        wt, v, bias, y, start, groups, b, c, o, p, q, cols, add, hb, prec = args[:15]
        if add:
            return self.native[grid](*args)
        _, _, _, h, w, _, _, _ = self.plan.shapes
        part, index = self._slice(groups, cols)
        if start != index * self.plan.width:
            raise RuntimeError("the one-buffer ggO launch used an unexpected column offset")
        direct = self.fwd.algorithm == "direct_fwd"
        xp, wp, yp = self.x[part], self.weight[part], self.out[part]
        bp = self.bias[part] if self.bias is not None else xp
        packed = xp if direct else self.v
        if not direct:
            dbwd._ggo_pack14[(triton.cdiv(c * 9 * cols, 256), groups)](
                xp, xp, packed, packed, start, groups, b, c, h, w, p, q,
                1, 1, cols, False, True, 256)
        config = self._config(grid, args, args[5:])
        native_grid = grid(config)
        rounded = args[15] if len(args) > 15 else False
        _joined_onebuf_mm[(*native_grid, 2)](
            wt, v, bias, y, wp, packed, xp, bp, yp, start, groups, b, c, h, w, o, p, q,
            cols, self.plan.gemm == "_ggo_onebuf_mm32", hb, rounded,
            direct, self.bias is not None, prec, self.precision, **config)


def _with_f4_schedule(driver, plan):
    schedule = dict(groups=plan.groups, tiles=plan.width, total_tiles=plan.total,
                    split_k=plan.split_k, streamed=plan.chunks > 1,
                    workspace_bytes=plan.scratch_bytes)

    def run(x, w, ai, aw, bias, go, _native_schedule, precision):
        return driver(x, w, ai, aw, bias, go, schedule, precision)

    return run


def _dbwd_python_function(name):
    function = getattr(dbwd, name, None)
    if not isinstance(function, FunctionType):
        raise RuntimeError(f"The installed grouped_conv_double_bwd does not expose the required Python driver {name}")
    return function


def fused_forward_dbwd_into(xf, wf, bf, x, w, ggi, ggw, go, ggb, *, plan, fwd,
                            precision, fwd_precision, workspace_mb, configs,
                            out_o, out_ggO, out_gI=None, out_gW=None):
    """Attach FWD to native ggO work and write separate supplied destinations.

    FWD and DBWD still use the original measured algorithms and launch shapes.
    No role mask is needed: xf/wf/out_o and x/w/out_ggO are explicit roles.
    This entry keeps the original full DBWD compute policy (including gW),
    since removing gW can disable the measured joint contraction route.
    """
    g, b, c, h, wi, o, p, q = plan.shapes
    if (xf.shape != (g, b, c, h, wi) or x.shape != xf.shape
            or wf.shape != (g, o, c, 3, 3) or w.shape != wf.shape
            or go.shape != (g, b, o, p, q)):
        raise ValueError("the paired FWD and DBWD must match the planned geometry")
    if out_o is None or out_ggO is None:
        raise ValueError("The into entry requires separate out_o and out_ggO destinations")
    _check_destination(out_o, go, "out_o")
    _check_destination(out_ggO, go, "out_ggO")
    _check_destination(out_gI, x, "out_gI")
    _check_destination(out_gW, w, "out_gW")
    if not hasattr(dbwd, plan.gemm):
        raise RuntimeError(f"The installed grouped_conv_double_bwd is missing the planned GEMM {plan.gemm}")
    with torch.cuda.device(x.device):
        allocator = _GgODestination(go, out_ggO, input=x, weight=w,
                                    out_gI=out_gI, out_gW=out_gW)
        hook = _ForwardAtGemm(plan, fwd, xf, wf, bf, out_o, fwd_precision, configs)
        driver_overrides = {plan.gemm: hook, **hook.transform_overrides()}
        dispatch_overrides = {}
        # ggO allocation lives in the dispatcher for F2 and onebuf and in
        # the selected F4 driver for F4. Redirect it within this call.
        if plan.driver == "_f4_large_batch":
            driver_overrides["torch"] = allocator
        elif plan.driver != "_f4_run_pass":
            dispatch_overrides["torch"] = allocator
        driver = _with_launch_override(_dbwd_python_function(plan.driver), **driver_overrides)
        if plan.driver == "_f4_run_pass":
            driver = _with_launch_override(_dbwd_python_function("_f4_double_backward"), _f4_run_pass=driver,
                                           torch=allocator)
            dispatch_name = "_f4_double_backward"
        else:
            dispatch_name = plan.driver
        dispatch_overrides[dispatch_name] = driver
        dispatch = _with_launch_override(_dbwd_python_function("convolution_double_backward"), **dispatch_overrides)
        stride = 2 if plan.planes == 1 else 1
        gg_o, gi, gw = dispatch(ggi, ggw, ggb, go, w, x, stride, 1, 1, False, 0, 1,
                                (True, True, True), precision=precision,
                                workspace_limit_mb=workspace_mb, algorithm=plan.route)
        if hook.base != g or hook.index or hook.output_job is not None:
            raise RuntimeError("the original DBWD did not finish all paired ggO chunks")
        gg_o, gi, gw = finish_dbwd_outputs(gg_o, gi, gw, out_ggO=out_ggO,
                                          out_gI=out_gI, out_gW=out_gW)
    return out_o, gg_o, gi, gw


def fused_forward_dbwd(xf, wf, bf, x, w, ggi, ggw, go, ggb, *, plan, fwd,
                       precision, fwd_precision, workspace_mb, configs):
    """Compatibility entry returning the original packed [O | ggO], gI, gW."""
    g, b, c, h, wi, o, p, q = plan.shapes
    with torch.cuda.device(x.device):
        mixed_y = go.new_empty((2 * g, b, o, p, q))
        _, _, gi, gw = fused_forward_dbwd_into(
            xf, wf, bf, x, w, ggi, ggw, go, ggb, plan=plan, fwd=fwd,
            precision=precision, fwd_precision=fwd_precision,
            workspace_mb=workspace_mb, configs=configs,
            out_o=mixed_y[:g], out_ggO=mixed_y[g:])
    return mixed_y, gi, gw


def serial_dbwd_dispatch(go, destination, f4_plan, *, input=None, weight=None,
                         out_gI=None, out_gW=None):
    """Call-local native dispatcher with optional fixed DBWD destinations.

    Only outputs are redirected. The native route, scratch policy and full
    compute flags are retained. Missing optional version-specific F4 helpers
    are required only when a caller supplies an explicit large-F4 plan.
    """
    allocator = _GgODestination(go, destination, input=input, weight=weight,
                                out_gI=out_gI, out_gW=out_gW)
    overrides = {"torch": allocator}
    for name in ("_f4_large_batch", "_f4_double_backward"):
        if hasattr(dbwd, name):
            overrides[name] = _with_launch_override(_dbwd_python_function(name), torch=allocator)
    if f4_plan is not None:
        if "_f4_large_batch" not in overrides:
            raise RuntimeError("An explicit large-F4 plan requires the native _f4_large_batch driver")
        overrides["_f4_large_batch"] = _with_f4_schedule(overrides["_f4_large_batch"], f4_plan)
    return _with_launch_override(_dbwd_python_function("convolution_double_backward"), **overrides)
