"""Forward-only contiguous group-first convolution. Legacy defaults preserved."""
import torch
import triton
import triton.language as tl

from networks.grouped_kernels._fwd_optimized import OPTIMIZED_ALGORITHMS, optimized_forward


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
          TK:tl.constexpr,RS_LOOP:tl.constexpr,MERGE_BATCH:tl.constexpr):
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


def grouped_conv2d(x, weight, bias=None, stride=1, padding=0,
                   dilation=1, groups=1, precision='ieee', *,
                   algorithm='image_tile', workspace_mb=256):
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
    if algorithm in OPTIMIZED_ALGORITHMS:
        if x.dtype != torch.float32 or precision != 'ieee':
            raise ValueError('Optimized candidates require FP32 IEEE')
        return optimized_forward(x, weight, bias, (g,b,c,o,h,w,r,s,p,q),
                                 (sh,sw,ph,pw,dh,dw), algorithm, workspace_mb)
    if algorithm in NEW_ALGORITHMS:
        if algorithm not in candidate_algorithms(p,q,x.dtype,precision):
            raise ValueError('New candidates require FP32 IEEE; position requires P*Q<=16')
        if algorithm == 'packed_bmm' and (torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != 'highest'):
            raise ValueError('packed_bmm requires FP32 matmul precision highest and TF32 disabled')
        return _new_forward(x,weight,bias,(g,b,c,o,h,w,r,s,p,q),
                            (sh,sw,ph,pw,dh,dw),algorithm,workspace_mb)
    merge_batch = algorithm == 'batch_tile'
    kernel = _conv_batch_tile if merge_batch else _conv
    positions, slices = (b*p*q, g) if merge_batch else (p*q, n)
    with torch.cuda.device(x.device):
        y = torch.empty((n,o,p,q),device=x.device,dtype=x.dtype)
        grid = lambda meta: (triton.cdiv(o,meta['TM'])*triton.cdiv(positions,meta['TN']), slices)
        kernel[grid](x,weight,bias if bias is not None else x,y,
                     g,b,c,h,w,o,r,s,p,q,sh,sw,ph,pw,dh,dw,bias is not None,precision,
                     MERGE_BATCH=merge_batch)
    return y


def conv2d_group_first(x, weight, bias=None, stride=1, padding=0,
                       dilation=1, precision='ieee', *, algorithm='image_tile',workspace_mb=256):
    if x.ndim != 5 or not x.is_contiguous():
        raise ValueError('Expected contiguous x=[G,B,C,H,W]')
    g, b, c, h, w = x.shape
    y = grouped_conv2d(x.view(g*b,c,h,w),weight,bias,stride,padding,dilation,
                       g,precision,algorithm=algorithm,workspace_mb=workspace_mb)
    return y.view(g,b,*y.shape[1:])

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


def _new_forward(x,w,bias,dims,spatial,method,workspace_mb):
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
        result=torch.empty((g,b,o,p,q),device=x.device,dtype=x.dtype)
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
