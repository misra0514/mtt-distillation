# 5.2 整理一下目前的一些helpers

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import random 
import warnings
import math


def build_global_group_mask(starting_params, fuse_mask_list):
    """
    starting_params: 已经 repeat 完成后的参数列表
                     每个 p 的 shape[0] = 原来的 * Fuse
    fuse_mask_list: 例如 [1,0]，长度 = Fuse
    返回：
        一个全局 1D bool mask，可直接作用于 flatten 后的 student_params
    """

    Fuse = len(fuse_mask_list)
    flat_masks = []

    for p in starting_params:
        if p.ndim == 0:
            # 标量可直接全 True
            flat_masks.append(torch.ones_like(p, dtype=torch.bool).reshape(-1))
            continue

        B = p.shape[0]        # 这是 repeat 后的总长度
        block = B // Fuse     # 每一组大小，例如 60020 // 2 = 30010

        # 构造这个参数自己的 mask
        mask = torch.zeros(B, dtype=torch.bool, device=p.device)
        for i, m in enumerate(fuse_mask_list):
            if m == 1:
                s = i * block
                e = (i + 1) * block
                mask[s:e] = True

        # 展成和 flatten 一致的一维
        mask = mask.reshape(-1).repeat_interleave(p[0].numel())

        flat_masks.append(mask)

    # 合并所有参数的 mask
    return torch.cat(flat_masks, 0)

def fuse_params_with_mask(starting_params, Fuse, mask_list):
    assert len(mask_list) == Fuse, "mask_list 长度必须等于 Fuse"
    fused_params = []
    fused_mask   = []
    for layer_idx, p in enumerate(starting_params):
        if p.ndim == 0:
            # 不复制标量（可以按你的需求修改，这里直接跳过）
            fused_params.append(p)
            fused_mask.append(torch.ones_like(p) * mask_list[0])
            continue
        repeat_shape = (int(Fuse),) + (1,) * (p.ndim - 1)
        fused_p = p.repeat(repeat_shape)
        fused_params.append(fused_p)
        masks = []
        for m in mask_list:
            masks.append(torch.ones_like(p) * m)
        fused_m = torch.cat(masks, dim=0)
        fused_mask.append(fused_m)
    student_params = [
        torch.cat([fp.reshape(-1) for fp in fused_params], dim=0).requires_grad_(True).cuda()
    ]
    mask = torch.cat([fm.reshape(-1) for fm in fused_mask], dim=0).cuda()
    return  student_params, mask

def split_half_snd_dim(param_list, fuse_mask_list, layout = 'b_f'):
    if layout == 'b_f':
        output = []
        Fuse = len(fuse_mask_list)
        # 找连续 1 的起点和终点
        start = fuse_mask_list.index(1)
        end = start + fuse_mask_list.count(1)   # 不包括 end（Python 切片习惯）

        for p in param_list:
            if p.ndim > 2:
                c = p.shape[1]
                block = c // Fuse               # 每一份的长度
                # 计算切片范围
                s = start * block
                e = end * block
                # 切分并保证连续（减少显存峰值）
                output.append(p[:, s:e, ...].contiguous())
                # output.append(p[:, s:e, ...])
                del p
            else:
                # 似乎只有x_out 系列是2维,在第一维切
                c = p.shape[0]
                block = c // Fuse               # 每一份的长度
                # 计算切片范围
                s = start * block
                e = end * block
                # 切分并保证连续（减少显存峰值）
                output.append(p[ s:e, ...].contiguous())
                # output.append(p[ s:e, ...])
                # output.append(p)
        return output
    elif layout == 'f_f':
        """切分 group-first 激活 [G*B,...]，部分保留时复制到独立 storage。"""
        Fuse = len(fuse_mask_list)
        start = fuse_mask_list.index(1)
        count = fuse_mask_list.count(1)
        end = start + count

        if fuse_mask_list[start:end] != [1] * count:
            raise ValueError("Active fuse lanes must be contiguous")

        output = []
        for p in param_list:
            if p.ndim == 0 or p.shape[0] % Fuse:
                raise ValueError("Expected activation with leading dimension G*B")

            if count == Fuse:
                output.append(p.contiguous())
            else:
                block = p.shape[0] // Fuse
                part = p[start * block:end * block, ...]
                output.append(part.clone(memory_format=torch.contiguous_format))

        return output




def split_half_snd_dim_countious(param_list, fuse_mask_list):
    # 测试用的接口。不做内存拷贝。 flattern之后再切片。再view回去。
    output = []
    Fuse = len(fuse_mask_list)
    active_fuse = fuse_mask_list.count(1)
    start = fuse_mask_list.index(1)
    end = start + active_fuse   # 不包括 end（Python 切片习惯）

    for p in param_list:
        if p.ndim > 2:
            block = p.shape[1] // Fuse

            target_shape = (
                p.shape[0],
                block * active_fuse,
                *p.shape[2:]
            )
            n = math.prod(target_shape)
            # 随便取一段连续内存，内容不保证有任何意义
            out = p.view(-1)[:n].clone().view(target_shape)

        else:
            # 似乎只有x_out 系列是2维,在第一维切
            c = p.shape[0]
            block = c // Fuse               # 每一份的长度
            # 计算切片范围
            s = start * block
            e = end * block
            # 切分并保证连续（减少显存峰值）
            output.append(p[ s:e, ...].contiguous())

    return output

def recover_params(flat_tensor, base_shapes, fusion):
    """
    flat_tensor: 一维的总参数向量 (例如 starting_params[0])
    shapes: 每一层参数的形状，按顺序排列
    fusion: 重复几次。 fusion永远是在第一维度
    return: 一个 list，元素为每层恢复出的 weight 参数
    """
    recovered = []
    pointer = 0
    for shape in base_shapes:
        # 当前参数 flatten 后的长度
        new_shape = (shape[0] * fusion,) + tuple(shape[1:])
        numel = torch.prod(torch.tensor(new_shape)).item()
        chunk = flat_tensor[pointer: pointer + numel]
        recovered.append(chunk.reshape(new_shape))
        pointer += numel
    return recovered

warnings.filterwarnings("ignore", category=DeprecationWarning)
def set_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  # 关闭自动优化，确保计算确定性
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"  # 保证 CUDA 计算稳定（仅对 PyTorch 1.8+ 有效）


def unflatten_like_reparam(flat_tensor, reparam_model):
    """
    Recover flat tensor using exactly the same shapes/order as ReparamModule.
    This avoids recover_params' old Fuse-specific assumptions.
    """
    pieces = flat_tensor.split(reparam_model._param_numels)
    return [
        p.view(shape)
        for p, shape in zip(pieces, reparam_model._param_shapes)
    ]

class ActiveSplitBufferPool:
    """
    Preallocate/reuse compact active-fuse buffers.

    用法限制：
    1. 只适合你这种 manual bwd/no_grad 场景。
    2. 返回的是 pool 里的 buffer，后续不能在 buffer 还要用的时候复用同一个 name。
    3. fuse_mask_list 里的 1 必须连续，比如 [1,1,0] 或 [0,1,1]。
    """

    def __init__(self, fuse_mask_list):
        self.fuse_mask_list = list(fuse_mask_list)
        self.full_fuse = len(fuse_mask_list)
        self.active_ids = [i for i, m in enumerate(fuse_mask_list) if int(m) == 1]

        assert len(self.active_ids) > 0, "fuse_mask_list 至少要有一个 active branch"

        expected = list(range(self.active_ids[0], self.active_ids[0] + len(self.active_ids)))
        assert self.active_ids == expected, (
            f"当前 prealloc split 只支持连续 active branch, got {fuse_mask_list}"
        )

        self.active_start = self.active_ids[0]
        self.active_fuse = len(self.active_ids)
        self.pool = {}

    def active_slice(self, p):
        """
        返回 active view，不分配新 storage。
        """
        Fuse = self.full_fuse
        start = self.active_start
        active = self.active_fuse

        if p.ndim > 2:
            # NCHW-like: [B, Fuse*C, H, W]
            dim = 1
        else:
            # 2D outputs: [Fuse*B, C] or [Fuse*B, num_classes]
            dim = 0

        dim_size = p.shape[dim]
        assert dim_size % Fuse == 0, (
            f"split dim size {dim_size} 不能被 Fuse={Fuse} 整除, shape={tuple(p.shape)}"
        )

        block = dim_size // Fuse
        s = start * block
        length = active * block

        return p.narrow(dim, s, length)

    def get_buffer(self, name, shape, dtype, device):
        key = name
        buf = self.pool.get(key, None)

        need_new = (
            buf is None
            or tuple(buf.shape) != tuple(shape)
            or buf.dtype != dtype
            or buf.device != device
        )

        if need_new:
            # contiguous compact buffer
            buf = torch.empty(tuple(shape), dtype=dtype, device=device)
            self.pool[key] = buf

        return buf

    def compact(self, name, p):
        """
        把 active slice copy 到预分配 buffer。
        返回 compact contiguous tensor。
        """
        q = self.active_slice(p)

        buf = self.get_buffer(
            name=name,
            shape=q.shape,
            dtype=q.dtype,
            device=q.device,
        )

        # GPU-to-GPU copy；q 可以是 non-contiguous view，buf 是 contiguous。
        buf.copy_(q, non_blocking=True)
        return buf

    def view(self, p):
        """
        只返回 active view，不释放 full storage。
        小 tensor 可以用这个减少 copy。
        """
        return self.active_slice(p)

    def clear(self):

        self.pool.clear()

"""Shared f_first operators and tensor utilities for Flex models.

The public entry is build_flex_ops(args), returning one FlexOps object and the
explicit reference-mode flag. Model code uses the shared into-style operations;
main uses their warmup/cache reporting methods. The private cache adapters keep
the existing Conv13 and Norm algorithms and their separate lifetimes. Dedicated
Conv24 configuration, views and route records belong to the model class.

This module does not own a model topology, a tape schema, an optimizer update,
or a workspace. ConvNet's three-block allocation and 13/24 scheduling live in
network_fused.py. Another Flex model may reuse compatible operators here,
but must provide its own topology and storage plan. Current optimized Norm,
Pool and CE contracts remain FP32, and Pool remains AvgPool2d(2, 2).

All operator callables are selected once during construction. Hybrid mode
replaces only explicitly supplied methods; in particular a Norm13 override
does not replace Norm backward or advertise its correction epilogue. Kernel
modules are imported only when an optimized adapter is explicitly created.
Use one ordered stream per ops instance: cached scratch is not concurrent.
"""
import importlib
import math as _pipeline_math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

__all__ = ['FlexOps', 'build_flex_ops', 'group_batch_size', 'tensor_same_view',
           'copy_unless_same', 'check_tensor_like']

_OP_NAMES = ('conv13', 'norm13', 'pool13', 'linear13', 'ce_double_bwd',
             'ce_bwd', 'linear_bwd', 'pool_bwd', 'norm_bwd', 'conv_bwd')





# Shared shape, layout and storage checks.


def _tensor_like(value, expected, name):
    if value is None or tuple(value.shape) != tuple(expected.shape):
        raise ValueError(f"{name}: expected shape {tuple(expected.shape)}")
    if value.dtype != expected.dtype or value.device != expected.device:
        raise ValueError(f"{name}: dtype/device must match the workspace")


def _same_view(a, b):
    return (a is b or (a.data_ptr() == b.data_ptr()
            and tuple(a.shape) == tuple(b.shape)
            and tuple(a.stride()) == tuple(b.stride())))


def _copy_unless_same(dst, src):
    if not _same_view(dst, src):
        dst.copy_(src)


def _groups(x, fuse):
    if not isinstance(fuse, int) or isinstance(fuse, bool) or fuse <= 0:
        raise ValueError("Fuse must be a positive integer")
    if x.ndim < 2 or x.shape[0] <= 0 or x.shape[0] % fuse:
        raise ValueError("The leading dimension must be positive and divisible by Fuse")
    return x.shape[0] // fuse


def _roles(primal_x, fuse_mask_list):
    mask = tuple(fuse_mask_list)
    if not mask or any(v not in (0, 1) for v in mask):
        raise ValueError("fuse_mask_list must be a nonempty host 0/1 sequence")
    if 0 not in mask or 1 not in mask:
        raise ValueError("Stage 1+3 requires both forward and old cohorts")
    if sum(a != b for a, b in zip(mask, mask[1:])) != 1:
        raise ValueError("Both cohorts must be contiguous, e.g. 1100 or 0011")
    if primal_x.ndim != 4:
        raise ValueError("Primal activations must be FF [F*B,C,H,W]")
    return mask, _groups(primal_x, len(mask)), mask.count(0)


def _check(name, tensor, shape, like, *, output=False):
    if tensor is None or tuple(tensor.shape) != tuple(shape):
        actual = None if tensor is None else tuple(tensor.shape)
        raise ValueError("{} must have shape {}, got {}".format(name, tuple(shape), actual))
    if tensor.device != like.device or tensor.dtype != like.dtype:
        raise ValueError("{} must match the activation device and dtype".format(name))
    if output and not tensor.is_contiguous():
        raise ValueError("{} must be contiguous".format(name))


def _optional(name, tensor, shape, like):
    if tensor is not None:
        _check(name, tensor, shape, like)


def _pair(value):
    if isinstance(value, int):
        return value, value
    values = tuple(value)
    if len(values) != 2:
        raise ValueError("Expected an integer or a pair")
    return values


def _pool_geometry(kernel_size, stride):
    if _pair(kernel_size) != (2, 2) or _pair(stride) != (2, 2):
        raise ValueError("This ConvNet reference supports AvgPool2d kernel=2, stride=2 only")


def _conv_shapes(x, weight, fuse, stride, padding, dilation):
    if x.ndim != 4 or weight.ndim != 4 or weight.shape[0] % fuse:
        raise ValueError("Convolution requires FF x and flat [F*Cout,Cin,Kh,Kw] weights")
    if weight.shape[1] != x.shape[1] or weight.shape[0] == 0:
        raise ValueError("Invalid per-model convolution channel dimensions")
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    dh, dw = _pair(dilation)
    kh, kw = weight.shape[2:]
    if sh <= 0 or sw <= 0 or dh <= 0 or dw <= 0 or ph < 0 or pw < 0:
        raise ValueError("Invalid convolution stride, padding, or dilation")
    ho = (x.shape[2] + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    wo = (x.shape[3] + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if min(ho, wo) <= 0:
        raise ValueError("Convolution output has an empty spatial dimension")
    _check("weight", weight, weight.shape, x)
    return weight.shape[0] // fuse, ho, wo


def _acc_dtype(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def _linear_geometry(primal_x, weight, fuse, logits):
    batch = _groups(primal_x, fuse)
    if logits.ndim != 2 or logits.shape[0] != fuse * batch or logits.shape[1] <= 0:
        raise ValueError("Linear logits must be [F*B,K]")
    features = primal_x[0].numel()
    classes = logits.shape[1]
    if weight.numel() != fuse * classes * features:
        raise ValueError("Linear weight must reshape to [F,K,I]")
    _check("weight", weight, weight.shape, primal_x)
    return batch, classes, features


def _conv13_check_storage(inputs, outputs):
    """Allow disjoint views of one allocation, reject overlapping write ranges.

    Here outputs includes the ENTIRE primal output. Its old half is live tape,
    so a tangent/correction must not overwrite it even though Conv13 writes
    only the new half. Contiguous views give exact byte intervals.
    """
    def interval(name, tensor):
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous; the adapter never repacks tensors")
        first = tensor.data_ptr()
        return name, tensor.device, first, first + tensor.numel() * tensor.element_size()
    sources = [interval(name, tensor) for name, tensor in inputs if tensor is not None]
    destinations = [interval(name, tensor) for name, tensor in outputs if tensor is not None]
    def overlap(a, b):
        return a[1] == b[1] and a[2] < b[3] and b[2] < a[3]
    for index, output in enumerate(destinations):
        for other in sources + destinations[:index]:
            if overlap(output, other):
                raise ValueError(f"{output[0]} overlaps live {other[0]}")


def _pipeline_batch(x, fuse):
    if (not isinstance(fuse, int) or isinstance(fuse, bool) or fuse < 1
            or x.ndim < 2 or x.shape[0] < 1 or x.shape[0] % fuse):
        raise ValueError('Require positive Fuse and group-first [Fuse*B,...] input')
    return x.shape[0] // fuse


def _pipeline_roles(x, mask):
    if (not isinstance(mask, (tuple, list)) or not mask
            or any(not isinstance(v, int) or isinstance(v, bool) or v not in (0, 1)
                   for v in mask)):
        raise ValueError('fuse_mask_list must be a nonempty list/tuple of integer 0/1')
    mask = tuple(mask)
    total, new = len(mask), sum(mask)
    old = total - new
    if not new or not old:
        raise ValueError('Stage13 requires both forward and double-backward cohorts')
    if mask not in ((1,) * new + (0,) * old, (0,) * old + (1,) * new):
        raise ValueError('Stage13 requires contiguous cohorts, such as 1100 or 0011')
    return total, _pipeline_batch(x, total), new, old, mask.index(1), mask.index(0)


def _pipeline_pool_geometry(kernel_size, stride):
    def pair(v):
        return (v, v) if isinstance(v, int) else tuple(v)
    if pair(kernel_size) != (2, 2) or pair(stride) != (2, 2):
        raise ValueError('This DC provider implements AvgPool2d kernel_size=stride=2')


def _pipeline_tensor(name, tensor, shape, like, *, output=False, integer=False):
    if (not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != tuple(shape)
            or not tensor.is_cuda or tensor.device != like.device
            or tensor.dtype != (torch.long if integer else torch.float32)
            or not tensor.is_contiguous()):
        kind = 'int64' if integer else 'FP32'
        raise ValueError(f'{name} must be contiguous CUDA {kind} {tuple(shape)} on {like.device}')
    if output and tensor.requires_grad:
        raise ValueError(f'{name} must be a non-autograd output buffer')


def _pipeline_storage(inputs, outputs):
    """Allow disjoint contiguous views, reject every live byte-range overlap."""
    def interval(t):
        begin = t.data_ptr()
        return begin, begin + t.numel() * t.element_size()
    def overlap(a, b):
        return max(a[0], b[0]) < min(a[1], b[1])
    live = [(name, interval(t)) for name, t in inputs if t is not None]
    written = []
    for name, tensor in outputs:
        if tensor is None:
            continue
        region = interval(tensor)
        for other, used in live + written:
            if overlap(region, used):
                raise ValueError(f'{name} overlaps live {other}')
        written.append((name, region))


def _pipeline_linear_geometry(x, weight, fuse, logits):
    batch = _pipeline_batch(x, fuse)
    features = _pipeline_math.prod(x.shape[1:])
    if (features < 1 or logits.ndim != 2 or logits.shape[0] != fuse * batch
            or logits.shape[1] < 1):
        raise ValueError('Linear logits must be [Fuse*B, positive_classes]')
    classes = logits.shape[1]
    if weight.numel() != fuse * classes * features:
        raise ValueError('Linear weight must contain Fuse*classes*features elements')
    return batch, classes, features


def _pipeline_bind(adapter, name):
    function = getattr(adapter, name, adapter)
    if not callable(function):
        raise TypeError(f'{name}_adapter must be callable or expose {name}()')
    return function


# Public utility aliases reuse the same functions without another call layer.
group_batch_size = _groups
tensor_same_view = _same_view
copy_unless_same = _copy_unless_same
check_tensor_like = _tensor_like


# Private cache owners; kept separate to preserve their tested lifetimes.


class _Conv13Adapter:
    """Bind fixed FF model slots to the separate-input Triton Conv13 API.

    The mask stays at this Python boundary. The low-level function receives
    independent contiguous FWD/DBWD views and independent output pointers.
    No cat, activation copy, weight repacking or GPU mask is required here.

    Plans are cached by the low-level complete workload description, including
    input/output alignment and precision. Tune during the main's warmup, then
    freeze_tuning() to reject unexpected cold workloads during measurement.
    The pipeline consumes only ggO and gI from DBWD, so no gW output or
    contraction is requested. Native transform scratch follows the chosen
    partial-output plan; activations and weights are rebound on every call.
    """

    supports_conv13_zero_tangent = True

    def __init__(self, module="networks.grouped_kernels.flexconv13_triton", *, tune=True,
                 precision=None, fwd_precision=None, workspace_mb=128,
                 fwd_workspace_mb=256, fwd_algorithm="auto", dbwd_algorithm="auto",
                 rounds=5, iterations=3, validate=True):
        import importlib
        self.module = importlib.import_module(module) if isinstance(module, str) else module
        for name in ("describe_flex_conv_13", "prepare_flex_conv_13", "flex_conv_13"):
            if not callable(getattr(self.module, name, None)):
                raise ImportError(f"Conv13 module is missing {name}; install both adapted kernel files")
        if not getattr(self.module, 'SUPPORTS_GW_ELISION', False):
            raise ImportError('Conv13 requires the updated flexconv13_triton.py and _flexconv13_kernels.py with gW elision')
        for name, value in (("precision", precision), ("fwd_precision", fwd_precision)):
            if value not in (None, "ieee", "tf32", "tf32x3"):
                raise ValueError(f"Invalid Conv13 {name}: {value}")
        if workspace_mb < 0 or fwd_workspace_mb < 0 or rounds < 1 or iterations < 1:
            raise ValueError("Conv13 workspace limits must be nonnegative and tuning counts positive")
        self.tune, self.precision, self.fwd_precision = bool(tune), precision, fwd_precision
        self.workspace_mb, self.fwd_workspace_mb = workspace_mb, fwd_workspace_mb
        self.fwd_algorithm, self.dbwd_algorithm = fwd_algorithm, dbwd_algorithm
        self.rounds, self.iterations = rounds, iterations
        self.validate = bool(validate)
        if not self.validate and not callable(getattr(self.module, 'execute_prepared_flex_conv_13', None)):
            raise ImportError('The trusted Conv13 launch requires the current flexconv13_triton.py')
        self._plans, self._plan_records = {}, []
        self._frozen = False
        self.calls = 0

    def freeze_tuning(self):
        """Forbid a new workload/plan after warmup; do not silently use serial."""
        self._frozen = True

    def unfreeze_tuning(self):
        self._frozen = False

    def plan_info(self):
        return [dict(record) for record in self._plan_records]

    def cache_info(self):
        return {"plans": len(self._plans), "calls": self.calls, "frozen": self._frozen,
                "gw_buffers": 0, "gw_bytes": 0}

    @torch.no_grad()
    def conv13(self, primal_x, tangent_x, weight, bias, *, old_grad_output,
               dd_weight, dd_bias, fuse_mask_list,
               out_primal, out_tangent, out_correction,
               stride=1, padding=1, dilation=1, use_tc=True, tangent_is_zero=False):
        if not isinstance(tangent_is_zero, bool):
            raise TypeError('tangent_is_zero must be a bool')
        mask, batch, old_groups = _roles(primal_x, fuse_mask_list)
        total, new_groups = len(mask), mask.count(1)
        co, ho, wo = _conv_shapes(primal_x, weight, total, stride, padding, dilation)
        ci, h, width = primal_x.shape[1:]
        kh, kw = weight.shape[2:]
        for name, tensor, shape in (
            ("tangent_x", tangent_x, (old_groups * batch, ci, h, width)),
            ("old_grad_output", old_grad_output, (old_groups * batch, co, ho, wo)),
            ("out_primal", out_primal, (total * batch, co, ho, wo)),
            ("out_tangent", out_tangent, (old_groups * batch, co, ho, wo)),
            ("out_correction", out_correction, (old_groups * batch, ci, h, width)),
        ):
            _check(name, tensor, shape, primal_x, output=name.startswith("out_"))
        _optional("bias", bias, (total * co,), primal_x)
        _optional("dd_weight", dd_weight, (old_groups * co, ci, kh, kw), primal_x)
        _optional("dd_bias", dd_bias, (old_groups * co,), primal_x)
        if self.validate:
            _conv13_check_storage(
                (("primal_x", primal_x), ("tangent_x", tangent_x), ("weight", weight),
                 ("bias", bias), ("old_grad_output", old_grad_output),
                 ("dd_weight", dd_weight), ("dd_bias", dd_bias)),
                (("out_primal", out_primal), ("out_tangent", out_tangent),
                 ("out_correction", out_correction)))

        # Disabling TC selects IEEE for BOTH branches. Explicit contradictory
        # flags are rejected rather than silently ignored by the backend.
        if not use_tc and any(p not in (None, "ieee") for p in (self.precision, self.fwd_precision)):
            raise ValueError("use_tc=False conflicts with a non-IEEE Conv13 precision")
        precision = (self.precision or "tf32x3") if use_tc else "ieee"
        fwd_precision = (self.fwd_precision or precision) if use_tc else "ieee"
        new_start, old_start = mask.index(1), mask.index(0)
        x = primal_x.view(total, batch, ci, h, width)
        w = weight.view(total, co, ci, kh, kw)
        new_x, old_x = x.narrow(0, new_start, new_groups), x.narrow(0, old_start, old_groups)
        new_w, old_w = w.narrow(0, new_start, new_groups), w.narrow(0, old_start, old_groups)
        new_bias = None if bias is None else bias.view(total, co).narrow(0, new_start, new_groups)
        old_ggi = None if tangent_is_zero else tangent_x.view(old_groups, batch, ci, h, width)
        old_go = old_grad_output.view(old_groups, batch, co, ho, wo)
        old_ggw = None if dd_weight is None else dd_weight.view(old_groups, co, ci, kh, kw)
        old_ggb = None if dd_bias is None else dd_bias.view(old_groups, co)
        out_o = out_primal.view(total, batch, co, ho, wo).narrow(0, new_start, new_groups)
        out_ggo = out_tangent.view(old_groups, batch, co, ho, wo)
        out_gi = out_correction.view(old_groups, batch, ci, h, width)

        # The separate-output API treats no gW destination as no gW work.
        # Neither a discarded parameter gradient nor its scratch is allocated.
        out_gw = None
        inputs = (new_x, new_w, new_bias, old_x, old_w, old_ggi, old_ggw, old_go, old_ggb)
        options = dict(out_o=out_o, out_ggO=out_ggo, out_gI=out_gi, out_gW=out_gw,
                       stride=stride, padding=padding, dilation=dilation,
                       precision=precision, fwd_precision=fwd_precision,
                       workspace_mb=self.workspace_mb, fwd_workspace_mb=self.fwd_workspace_mb,
                       fwd_algorithm=self.fwd_algorithm, dbwd_algorithm=self.dbwd_algorithm)
        key = (self.module.describe_flex_conv_13(*inputs, **options) if self.validate else
               self.module.describe_flex_conv_13(*inputs, **options, validate=False))
        plan = self._plans.get(key)
        if plan is None:
            if self._frozen:
                raise RuntimeError("New Conv13 workload after warmup; unfreeze/prepare before timing")
            if not self.validate:
                # The low-level prepare sees only the new primal output view.
                # Validate the untouched old primal region at the workspace
                # boundary too, once per cold workload.
                _conv13_check_storage(
                    (("primal_x", primal_x), ("tangent_x", tangent_x), ("weight", weight),
                     ("bias", bias), ("old_grad_output", old_grad_output),
                     ("dd_weight", dd_weight), ("dd_bias", dd_bias)),
                    (("out_primal", out_primal), ("out_tangent", out_tangent),
                     ("out_correction", out_correction)))
            plan = self.module.prepare_flex_conv_13(
                *inputs, **options, tune=self.tune, rounds=self.rounds, iterations=self.iterations)
            self._plans[key] = plan
            self._plan_records.append({
                "fwd_groups": new_groups, "dbwd_groups": old_groups, "batch": batch,
                "input": (ci, h, width), "out_channels": co, "kernel": (kh, kw),
                "precision": precision, "fwd_precision": fwd_precision,
                "execution": getattr(plan, "execution", "unknown"),
                "fwd_algorithm": getattr(plan, "fwd_algorithm", self.fwd_algorithm),
                "dbwd_algorithm": getattr(plan, "dbwd_algorithm", self.dbwd_algorithm),
                "partial_ggo_algorithm": getattr(plan, "partial_ggo_algorithm", None),
                "partial_gi_algorithm": getattr(plan, "partial_gi_algorithm", None),
                "computes_gW": False, "zero_input_tangent": tangent_is_zero,
                "serial_ms": getattr(plan, "serial_ms", None),
                "selected_ms": getattr(plan, "selected_ms", None),
            })
        # Tuning may have last written a different candidate's outputs. Always
        # run the selected plan once before the next network layer consumes them.
        if self.validate:
            self.module.flex_conv_13(*inputs, **options, plan=plan)
        else:
            self.module.execute_prepared_flex_conv_13(*inputs, out_o=out_o,
                out_ggO=out_ggo, out_gI=out_gi, out_gW=out_gw, plan=plan)
        self.calls += 1


class _NormAdapter:
    """Cache pointer-free Norm13/Norm24 templates and small reduction scratch.

    Current activations, weights and matching seeds are rebound every call.
    A template never owns an old seed or activation. With validate=False the
    first prepare still validates all tensors; steady calls rely on the fixed
    workspace driver's validation and avoid repeating full pointer checks.
    """

    def __init__(self, module="networks.grouped_kernels.flexnorm13", *, config13=None,
                 config_bwd=None, validate=True, module24=None):
        import importlib
        self.module = importlib.import_module(module) if isinstance(module, str) else module
        self.module24 = self.module if module24 is None else module24
        self.config13 = self.module.KernelConfig() if config13 is None else config13
        self.config_bwd = self.module24.KernelConfig() if config_bwd is None else config_bwd
        self.validate = bool(validate)
        self._templates13, self._templates_bwd, self._partial_scratch = {}, {}, {}
        self._frozen = False
        self.calls13 = self.calls_bwd = 0

    def freeze_tuning(self):
        self._frozen = True

    def unfreeze_tuning(self):
        self._frozen = False

    def cache_info(self):
        scratch = {t.data_ptr(): t for template in self._templates_bwd.values()
                   for t in (template.partial_weight, template.partial_bias) if t is not None}
        return {"norm13_templates": len(self._templates13),
                "norm_bwd_templates": len(self._templates_bwd),
                "scratch_bytes": sum(t.numel()*t.element_size() for t in scratch.values()),
                "norm13_calls": self.calls13, "norm_bwd_calls": self.calls_bwd,
                "frozen": self._frozen, "validate": self.validate,
                "config13": str(self.config13), "config_bwd": str(self.config_bwd)}

    @torch.no_grad()
    def norm13(self, primal_x, tangent_x, weight, bias, *, old_x_pool, old_dx_pool,
               dd_weight, dd_bias, fuse_mask_list, eps=1e-5,
               out_primal, out_tangent, out_correction):
        key = (tuple(primal_x.shape), tuple(tangent_x.shape), primal_x.device,
               primal_x.dtype, tuple(fuse_mask_list), float(eps), weight is not None,
               bias is not None, dd_weight is not None, dd_bias is not None)
        options = dict(old_x_pool=old_x_pool, old_dx_pool=old_dx_pool,
                       dd_weight=dd_weight, dd_bias=dd_bias, out_primal=out_primal,
                       out_tangent=out_tangent, out_correction=out_correction)
        template = self._templates13.get(key)
        if template is None:
            if self._frozen:
                raise RuntimeError('New Norm13 workload after warmup; prepare before timing')
            template = self.module.prepare_norm13_into(
                primal_x, tangent_x, weight, bias, **options,
                fuse_mask_list=fuse_mask_list, eps=eps, config=self.config13)
            self._templates13[key] = template
        launch = template.launch if self.validate else template.launch_unchecked
        launch(primal_x, tangent_x, weight, bias, **options)
        self.calls13 += 1

    @torch.no_grad()
    def norm_bwd(self, primal_x, weight, primal_relu, grad_output, *, Fuse, eps=1e-5,
                 out_grad_input, out_grad_weight, out_grad_bias,
                 add_dx=None, add_dx_group_start=0):
        key = (tuple(primal_x.shape), tuple(weight.shape), primal_x.device,
               primal_x.dtype, Fuse, float(eps), out_grad_bias is not None,
               None if add_dx is None else tuple(add_dx.shape), add_dx_group_start)
        options = dict(out_grad_input=out_grad_input, out_grad_weight=out_grad_weight,
                       out_grad_bias=out_grad_bias, add_dx=add_dx)
        template = self._templates_bwd.get(key)
        if template is None:
            if self._frozen:
                raise RuntimeError('New Norm backward workload after warmup; prepare before timing')
            batch = primal_x.shape[0]//Fuse
            scratch_key = (Fuse, batch, primal_x.shape[1], primal_x.device, primal_x.dtype,
                           out_grad_bias is not None)
            partial_weight, partial_bias = self._partial_scratch.get(scratch_key, (None, None))
            template = self.module24.prepare_norm_bwd_into(
                primal_x, weight, primal_relu, grad_output, **options, Fuse=Fuse,
                eps=eps, config=self.config_bwd, add_dx_group_start=add_dx_group_start,
                partial_weight=partial_weight, partial_bias=partial_bias)
            self._templates_bwd[key] = template
            self._partial_scratch[scratch_key] = (template.partial_weight, template.partial_bias)
        launch = template.launch if self.validate else template.launch_unchecked
        launch(primal_x, weight, primal_relu, grad_output, **options)
        self.calls_bwd += 1


class _TorchReferenceOps:
    """Explicit validation backend; internal allocation/copy costs are expected."""

    @torch.no_grad()
    def conv13(
        self, primal_x, tangent_x, weight, bias, *, old_grad_output,
        dd_weight, dd_bias, fuse_mask_list,
        out_primal, out_tangent, out_correction,
        stride=1, padding=1, dilation=1, use_tc=True,
    ):
        mask, batch, old_groups = _roles(primal_x, fuse_mask_list)
        fuse = len(mask)
        channels, ho, wo = _conv_shapes(primal_x, weight, fuse, stride, padding, dilation)
        old_x_shape = (old_groups * batch, *primal_x.shape[1:])
        old_y_shape = (old_groups * batch, channels, ho, wo)
        _check("tangent_x", tangent_x, old_x_shape, primal_x)
        _check("old_grad_output", old_grad_output, old_y_shape, primal_x)
        _optional("bias", bias, (fuse * channels,), primal_x)
        _optional("dd_weight", dd_weight, (old_groups * channels, *weight.shape[1:]), primal_x)
        _optional("dd_bias", dd_bias, (old_groups * channels,), primal_x)
        _check("out_primal", out_primal, (fuse * batch, channels, ho, wo), primal_x, output=True)
        _check("out_tangent", out_tangent, old_y_shape, primal_x, output=True)
        _check("out_correction", out_correction, old_x_shape, primal_x, output=True)

        old_index = 0
        for group, is_forward in enumerate(mask):
            rows = slice(group * batch, (group + 1) * batch)
            cols = slice(group * channels, (group + 1) * channels)
            if is_forward:
                b = None if bias is None else bias[cols]
                out_primal[rows].copy_(F.conv2d(primal_x[rows], weight[cols], b,
                                               stride, padding, dilation, groups=1))
                continue

            old_rows = slice(old_index * batch, (old_index + 1) * batch)
            old_cols = slice(old_index * channels, (old_index + 1) * channels)
            propagated = F.conv2d(tangent_x[old_rows], weight[cols], None,
                                  stride, padding, dilation, groups=1)
            if dd_weight is None:
                out_correction[old_rows].zero_()
            else:
                dw = dd_weight[old_cols]
                propagated.add_(F.conv2d(primal_x[rows], dw, None,
                                         stride, padding, dilation, groups=1))
                out_correction[old_rows].copy_(torch.nn.grad.conv2d_input(
                    primal_x[rows].shape, dw, old_grad_output[old_rows],
                    stride=stride, padding=padding, dilation=dilation, groups=1))
            if dd_bias is not None:
                propagated.add_(dd_bias[old_cols].view(1, channels, 1, 1))
            out_tangent[old_rows].copy_(propagated)
            old_index += 1

    @torch.no_grad()
    def norm13(
        self, primal_x, tangent_x, weight, bias, *, old_x_pool, old_dx_pool,
        dd_weight, dd_bias, fuse_mask_list, eps=1e-5,
        out_primal, out_tangent, out_correction,
    ):
        mask, batch, old_groups = _roles(primal_x, fuse_mask_list)
        fuse, channels = len(mask), primal_x.shape[1]
        if eps <= 0:
            raise ValueError("eps must be positive")
        old_shape = (old_groups * batch, *primal_x.shape[1:])
        for name, tensor in (("tangent_x", tangent_x), ("old_x_pool", old_x_pool),
                             ("old_dx_pool", old_dx_pool)):
            _check(name, tensor, old_shape, primal_x)
        _check("weight", weight, (fuse * channels,), primal_x)
        _optional("bias", bias, (fuse * channels,), primal_x)
        _optional("dd_weight", dd_weight, (old_groups * channels,), primal_x)
        _optional("dd_bias", dd_bias, (old_groups * channels,), primal_x)
        _check("out_primal", out_primal, primal_x.shape, primal_x, output=True)
        _check("out_tangent", out_tangent, old_shape, primal_x, output=True)
        _check("out_correction", out_correction, old_shape, primal_x, output=True)

        dtype, dims = _acc_dtype(primal_x), (-2, -1)
        gamma = weight.reshape(fuse, channels).to(dtype=dtype)
        beta = None if bias is None else bias.reshape(fuse, channels).to(dtype=dtype)
        dd_gamma = None if dd_weight is None else dd_weight.reshape(old_groups, channels).to(dtype=dtype)
        dd_beta = None if dd_bias is None else dd_bias.reshape(old_groups, channels).to(dtype=dtype)
        old_index = 0
        for group, is_forward in enumerate(mask):
            rows = slice(group * batch, (group + 1) * batch)
            x = primal_x[rows].to(dtype=dtype)
            xc = x - x.mean(dim=dims, keepdim=True)
            r = (xc.square().mean(dim=dims, keepdim=True) + eps).rsqrt()
            z = xc * r
            gam = gamma[group].view(1, channels, 1, 1)
            if is_forward:
                y = gam * z
                if beta is not None:
                    y = y + beta[group].view(1, channels, 1, 1)
                out_primal[rows].copy_(torch.relu(y))
                continue

            old_rows = slice(old_index * batch, (old_index + 1) * batch)
            v = tangent_x[old_rows].to(dtype=dtype)
            relu_mask = old_x_pool[old_rows] > 0
            h = old_dx_pool[old_rows].to(dtype=dtype) * relu_mask
            vc = v - v.mean(dim=dims, keepdim=True)
            hc = h - h.mean(dim=dims, keepdim=True)
            a = (z * v).mean(dim=dims, keepdim=True)
            b = (z * h).mean(dim=dims, keepdim=True)
            t = (vc * hc).mean(dim=dims, keepdim=True)
            propagated = gam * r * (vc - z * a)
            correction = gam * r.square() * (-a * hc - b * vc - t * z + 3 * a * b * z)
            if dd_gamma is not None:
                seed = dd_gamma[old_index].view(1, channels, 1, 1)
                propagated = propagated + seed * z
                correction = correction + seed * r * (hc - z * b)
            if dd_beta is not None:
                propagated = propagated + dd_beta[old_index].view(1, channels, 1, 1)
            out_tangent[old_rows].copy_(propagated * relu_mask)
            # The correction is not post-multiplied by the ReLU mask: the
            # normalization Hessian couples different spatial positions.
            out_correction[old_rows].copy_(correction)
            old_index += 1

    @torch.no_grad()
    def pool13(
        self, primal_x, tangent_x, *, fuse_mask_list,
        out_primal, out_tangent, kernel_size=2, stride=2,
    ):
        mask, batch, old_groups = _roles(primal_x, fuse_mask_list)
        _pool_geometry(kernel_size, stride)
        channels, height, width = primal_x.shape[1:]
        ho, wo = height // 2, width // 2
        if min(ho, wo) <= 0:
            raise ValueError("Pooling output must be nonempty")
        _check("tangent_x", tangent_x, (old_groups * batch, channels, height, width), primal_x)
        _check("out_primal", out_primal, (len(mask) * batch, channels, ho, wo), primal_x, output=True)
        _check("out_tangent", out_tangent, (old_groups * batch, channels, ho, wo), primal_x, output=True)
        old_index = 0
        for group, is_forward in enumerate(mask):
            if is_forward:
                rows = slice(group * batch, (group + 1) * batch)
                out_primal[rows].copy_(F.avg_pool2d(primal_x[rows], kernel_size=2, stride=2))
            else:
                rows = slice(old_index * batch, (old_index + 1) * batch)
                out_tangent[rows].copy_(F.avg_pool2d(tangent_x[rows], kernel_size=2, stride=2))
                old_index += 1

    @torch.no_grad()
    def linear13(
        self, primal_x, tangent_x, weight, bias, *, old_grad_output,
        dd_weight, dd_bias, fuse_mask_list,
        out_primal, out_tangent, out_correction,
    ):
        mask, batch, old_groups = _roles(primal_x, fuse_mask_list)
        fuse = len(mask)
        _, classes, features = _linear_geometry(primal_x, weight, fuse, out_primal)
        old_shape = (old_groups * batch, *primal_x.shape[1:])
        _check("tangent_x", tangent_x, old_shape, primal_x)
        _check("old_grad_output", old_grad_output, (old_groups * batch, classes), primal_x)
        _check("out_primal", out_primal, (fuse * batch, classes), primal_x, output=True)
        _check("out_tangent", out_tangent, (old_groups * batch, classes), primal_x, output=True)
        _check("out_correction", out_correction, old_shape, primal_x, output=True)
        for name, tensor, count in (("bias", bias, fuse * classes),
                                    ("dd_weight", dd_weight, old_groups * classes * features),
                                    ("dd_bias", dd_bias, old_groups * classes)):
            if tensor is not None:
                if tensor.numel() != count:
                    raise ValueError("Invalid {} size".format(name))
                _check(name, tensor, tensor.shape, primal_x)

        x = primal_x.reshape(fuse, batch, features)
        v = tangent_x.reshape(old_groups, batch, features)
        w = weight.reshape(fuse, classes, features)
        b = None if bias is None else bias.reshape(fuse, classes)
        dw = None if dd_weight is None else dd_weight.reshape(old_groups, classes, features)
        db = None if dd_bias is None else dd_bias.reshape(old_groups, classes)
        go = old_grad_output.reshape(old_groups, batch, classes)
        yp = out_primal.view(fuse, batch, classes)
        yt = out_tangent.view(old_groups, batch, classes)
        corr = out_correction.view(old_groups, batch, features)
        old_index = 0
        for group, is_forward in enumerate(mask):
            if is_forward:
                torch.mm(x[group], w[group].t(), out=yp[group])
                if b is not None:
                    yp[group].add_(b[group])
                continue
            torch.mm(v[old_index], w[group].t(), out=yt[old_index])
            if dw is None:
                corr[old_index].zero_()
            else:
                yt[old_index].add_(torch.mm(x[group], dw[old_index].t()))
                torch.mm(go[old_index], dw[old_index], out=corr[old_index])
            if db is not None:
                yt[old_index].add_(db[old_index])
            old_index += 1

    @torch.no_grad()
    def ce_double_bwd(self, logits, tangent, *, Fuse, out):
        if logits.ndim != 2:
            raise ValueError("CE logits must have shape [Fuse*B,K]")
        batch = _groups(logits, Fuse)
        _check("tangent", tangent, logits.shape, logits)
        _check("out", out, logits.shape, logits, output=True)
        dtype = _acc_dtype(logits)
        p = torch.softmax(logits.to(dtype=dtype), dim=-1)
        v = tangent.to(dtype=dtype)
        out.copy_(p * (v - (p * v).sum(dim=-1, keepdim=True)) / batch)

    @torch.no_grad()
    def ce_bwd(self, logits, target, *, Fuse, out):
        if logits.ndim != 2:
            raise ValueError("CE logits must have shape [Fuse*B,K]")
        batch = _groups(logits, Fuse)
        if tuple(target.shape) != (logits.shape[0],) or target.device != logits.device:
            raise ValueError("CE target must be compact [Fuse*B] on the logits device")
        if target.dtype != torch.long:
            raise ValueError("CE target must have dtype torch.long")
        _check("out", out, logits.shape, logits, output=True)
        p = torch.softmax(logits.to(dtype=_acc_dtype(logits)), dim=-1)
        p[torch.arange(logits.shape[0], device=logits.device), target] -= 1
        out.copy_(p / batch)

    @torch.no_grad()
    def pool_bwd(self, primal_x, grad_output, *, out, kernel_size=2, stride=2):
        _pool_geometry(kernel_size, stride)
        if primal_x.ndim != 4:
            raise ValueError("Pool input must be NCHW")
        rows, channels, height, width = primal_x.shape
        ho, wo = height // 2, width // 2
        _check("grad_output", grad_output, (rows, channels, ho, wo), primal_x)
        _check("out", out, primal_x.shape, primal_x, output=True)
        # AvgPool2d floor mode omits a final odd row/column. Those input
        # gradients must become zero on every call, including buffer reuse.
        out.zero_()
        scaled = grad_output * 0.25
        for row in range(2):
            for col in range(2):
                out[:, :, row:2 * ho:2, col:2 * wo:2].copy_(scaled)

    @torch.no_grad()
    def linear_bwd(
        self, primal_x, weight, grad_output, *, Fuse,
        out_grad_input, out_grad_weight, out_grad_bias,
    ):
        batch, classes, features = _linear_geometry(primal_x, weight, Fuse, grad_output)
        _check("grad_output", grad_output, (Fuse * batch, classes), primal_x)
        _check("out_grad_input", out_grad_input, primal_x.shape, primal_x, output=True)
        _check("out_grad_weight", out_grad_weight, weight.shape, primal_x, output=True)
        if out_grad_bias is not None:
            if out_grad_bias.numel() != Fuse * classes:
                raise ValueError("out_grad_bias must contain Fuse*K values")
            _check("out_grad_bias", out_grad_bias, out_grad_bias.shape, primal_x, output=True)
        x = primal_x.reshape(Fuse, batch, features)
        w = weight.reshape(Fuse, classes, features)
        go = grad_output.reshape(Fuse, batch, classes)
        torch.bmm(go, w, out=out_grad_input.view(Fuse, batch, features))
        torch.bmm(go.transpose(1, 2), x, out=out_grad_weight.view(Fuse, classes, features))
        if out_grad_bias is not None:
            torch.sum(go, dim=1, out=out_grad_bias.view(Fuse, classes))

    @torch.no_grad()
    def norm_bwd(
        self, primal_x, weight, primal_relu, grad_output, *, Fuse, eps=1e-5,
        out_grad_input, out_grad_weight, out_grad_bias,
    ):
        batch = _groups(primal_x, Fuse)
        if primal_x.ndim != 4 or eps <= 0:
            raise ValueError("Norm input must be FF NCHW and eps must be positive")
        channels = primal_x.shape[1]
        _check("weight", weight, (Fuse * channels,), primal_x)
        _check("primal_relu", primal_relu, primal_x.shape, primal_x)
        _check("grad_output", grad_output, primal_x.shape, primal_x)
        _check("out_grad_input", out_grad_input, primal_x.shape, primal_x, output=True)
        _check("out_grad_weight", out_grad_weight, weight.shape, primal_x, output=True)
        if out_grad_bias is not None:
            _check("out_grad_bias", out_grad_bias, (Fuse * channels,), primal_x, output=True)
        dtype, dims = _acc_dtype(primal_x), (-2, -1)
        gamma = weight.reshape(Fuse, channels).to(dtype=dtype)
        for group in range(Fuse):
            rows = slice(group * batch, (group + 1) * batch)
            cols = slice(group * channels, (group + 1) * channels)
            x = primal_x[rows].to(dtype=dtype)
            h = grad_output[rows].to(dtype=dtype) * (primal_relu[rows] > 0)
            xc = x - x.mean(dim=dims, keepdim=True)
            r = (xc.square().mean(dim=dims, keepdim=True) + eps).rsqrt()
            z = xc * r
            dx = gamma[group].view(1, channels, 1, 1) * r * (
                h - h.mean(dim=dims, keepdim=True) - z * (z * h).mean(dim=dims, keepdim=True))
            out_grad_input[rows].copy_(dx)
            out_grad_weight[cols].copy_((h * z).sum(dim=(0, 2, 3)))
            if out_grad_bias is not None:
                out_grad_bias[cols].copy_(h.sum(dim=(0, 2, 3)))

    @torch.no_grad()
    def conv_bwd(
        self, primal_x, weight, grad_output, *, Fuse,
        out_grad_input, out_grad_weight, out_grad_bias,
        stride=1, padding=1, dilation=1, use_tc=True,
    ):
        batch = _groups(primal_x, Fuse)
        channels, ho, wo = _conv_shapes(primal_x, weight, Fuse, stride, padding, dilation)
        _check("grad_output", grad_output, (Fuse * batch, channels, ho, wo), primal_x)
        _check("out_grad_input", out_grad_input, primal_x.shape, primal_x, output=True)
        _check("out_grad_weight", out_grad_weight, weight.shape, primal_x, output=True)
        if out_grad_bias is not None:
            _check("out_grad_bias", out_grad_bias, (Fuse * channels,), primal_x, output=True)
        for group in range(Fuse):
            rows = slice(group * batch, (group + 1) * batch)
            cols = slice(group * channels, (group + 1) * channels)
            out_grad_input[rows].copy_(torch.nn.grad.conv2d_input(
                primal_x[rows].shape, weight[cols], grad_output[rows],
                stride=stride, padding=padding, dilation=dilation, groups=1))
            out_grad_weight[cols].copy_(torch.nn.grad.conv2d_weight(
                primal_x[rows], weight[cols].shape, grad_output[rows],
                stride=stride, padding=padding, dilation=dilation, groups=1))
            if out_grad_bias is not None:
                out_grad_bias[cols].copy_(grad_output[rows].sum(dim=(0, 2, 3)))


def _adapter_owner(adapter):
    """Allow either a cache owner or its bound operation method."""
    return getattr(adapter, '__self__', adapter)


def _supports_correction(backend, flag, native_type):
    owner = _adapter_owner(backend)
    return bool(getattr(owner, flag, isinstance(owner, native_type)))


class FlexOps:
    """One facade for operator calls, warmup control and cache reporting.

    With base_ops=None Conv13, Norm13 and Norm backward adapters are required;
    the remaining shared operations use their native implementations. Unless
    explicitly supplied, conv_bwd is None so the model uses its own Conv24
    method. With a base provider, only supplied adapters override it.
    Selection happens once; calls have no proxy chain.
    A custom Stage24 adapter may advertise supports_conv_bwd_add or
    supports_norm_bwd_add. Absent that flag, external correction addition is
    retained. Model-owned Conv24 leaves the correction outside the kernel;
    the Norm backward adapter retains its epilogue.
    """

    def __init__(self, base_ops=None, *, conv13_adapter=None,
                 norm13_adapter=None, conv_bwd_adapter=None,
                 norm_bwd_adapter=None, kernel_module=None, validate=True):
        replacements = {'conv13': conv13_adapter, 'norm13': norm13_adapter,
                        'conv_bwd': conv_bwd_adapter, 'norm_bwd': norm_bwd_adapter}
        native = base_ops is None
        if native:
            missing = [name for name, adapter in replacements.items()
                       if adapter is None and name != 'conv_bwd']
            if missing:
                raise TypeError('Complete native FlexOps requires adapters for: ' + ', '.join(missing))
            if kernel_module is None:
                kernel_module = getattr(_adapter_owner(norm13_adapter), 'module', None)
            if kernel_module is None:
                kernel_module = 'networks.grouped_kernels.flexnorm13'
            if isinstance(kernel_module, str):
                kernel_module = importlib.import_module(kernel_module)
            self._pipeline_pool13_kernel = kernel_module._pipeline_pool13_kernel
            module24 = getattr(_adapter_owner(norm_bwd_adapter), 'module24', kernel_module)
            self._pipeline_pool_bwd_kernel = module24._pipeline_pool_bwd_kernel
            self._pipeline_ce_kernel = kernel_module._pipeline_ce_kernel
            self._pipeline_cdiv = kernel_module.triton.cdiv
            self._pipeline_next_power_of_2 = kernel_module.triton.next_power_of_2
            selected = {name: getattr(self, name) for name in _OP_NAMES if name not in replacements}
            selected['conv_bwd'] = None
        else:
            selected = {name: getattr(base_ops, name, None) for name in _OP_NAMES}
            missing = [name for name, function in selected.items() if not callable(function)]
            if missing:
                raise TypeError('Fusion provider is missing: ' + ', '.join(missing))
        for name, adapter in replacements.items():
            if adapter is not None:
                selected[name] = _pipeline_bind(adapter, name)
        for name, function in selected.items():
            setattr(self, name, function)

        conv_owner = _adapter_owner(conv_bwd_adapter if conv_bwd_adapter is not None else base_ops)
        self.supports_conv_bwd_add = bool(getattr(conv_owner, 'supports_conv_bwd_add', False))
        conv13_owner = _adapter_owner(conv13_adapter if conv13_adapter is not None else base_ops)
        self.supports_conv13_zero_tangent = bool(getattr(conv13_owner, 'supports_conv13_zero_tangent', False))
        self.supports_norm_bwd_add = _supports_correction(
            norm_bwd_adapter if norm_bwd_adapter is not None else base_ops,
            'supports_norm_bwd_add', _NormAdapter)
        self._conv13_adapter = _adapter_owner(conv13_adapter)
        self._norm13_adapter = _adapter_owner(norm13_adapter)
        self._norm_bwd_adapter = _adapter_owner(norm_bwd_adapter)
        self.has_conv13 = conv13_adapter is not None
        self.has_norm = norm13_adapter is not None or norm_bwd_adapter is not None
        self.validate = bool(validate)
        # One Norm owner usually serves both directions; do not count/freeze twice.
        self._tuning_owners = []
        for owner in (self._conv13_adapter, self._norm13_adapter, self._norm_bwd_adapter):
            if owner is not None and not any(owner is old for old in self._tuning_owners):
                self._tuning_owners.append(owner)

    def freeze_tuning(self):
        for owner in self._tuning_owners:
            method = getattr(owner, 'freeze_tuning', None)
            if method is not None:
                method()

    def unfreeze_tuning(self):
        for owner in self._tuning_owners:
            method = getattr(owner, 'unfreeze_tuning', None)
            if method is not None:
                method()

    def conv13_plan_info(self):
        method = getattr(self._conv13_adapter, 'plan_info', None)
        return [] if method is None else method()

    def conv13_cache_info(self):
        method = getattr(self._conv13_adapter, 'cache_info', None)
        return {} if method is None else method()

    def norm_cache_info(self):
        owner = self._norm13_adapter if self._norm13_adapter is not None else self._norm_bwd_adapter
        if owner is None:
            return None
        method = getattr(owner, 'cache_info', None)
        return {} if method is None else method()

    @torch.no_grad()
    def pool13(self, primal_x, tangent_x, *, fuse_mask_list,
               out_primal, out_tangent, kernel_size=2, stride=2):
        _pipeline_pool_geometry(kernel_size, stride)
        total, batch, new, old, new_start, _ = _pipeline_roles(primal_x, fuse_mask_list)
        if primal_x.ndim != 4:
            raise ValueError('Pool13 requires contiguous group-first NCHW')
        channels, height, width = primal_x.shape[1:]
        ho, wo = height // 2, width // 2
        if min(channels, ho, wo) < 1:
            raise ValueError('Pool13 requires positive channels and nonempty output')
        if self.validate:
            for name, tensor, shape, output in (
                ('primal_x', primal_x, primal_x.shape, False),
                ('tangent_x', tangent_x, (old * batch, channels, height, width), False),
                ('out_primal', out_primal, (total * batch, channels, ho, wo), True),
                ('out_tangent', out_tangent, (old * batch, channels, ho, wo), True),
            ):
                _pipeline_tensor(name, tensor, shape, primal_x, output=output)
            _pipeline_storage((('primal_x', primal_x), ('tangent_x', tangent_x)),
                     (('out_primal', out_primal), ('out_tangent', out_tangent)))
        with torch.cuda.device(primal_x.device):
            self._pipeline_pool13_kernel[(self._pipeline_cdiv(batch * channels * ho * wo, 256), total)](
                primal_x, tangent_x, out_primal, out_tangent,
                batch, channels, height, width, ho, wo, new, new_start, 256,
                num_warps=4)


    @torch.no_grad()
    def pool_bwd(self, primal_x, grad_output, *, out, kernel_size=2, stride=2):
        _pipeline_pool_geometry(kernel_size, stride)
        if primal_x.ndim != 4 or min(primal_x.shape) < 1:
            raise ValueError('Pool backward requires nonempty NCHW input')
        rows, channels, height, width = primal_x.shape
        ho, wo = height // 2, width // 2
        if min(ho, wo) < 1:
            raise ValueError('Pool backward requires nonempty pooled geometry')
        if self.validate:
            _pipeline_tensor('primal_x', primal_x, primal_x.shape, primal_x)
            _pipeline_tensor('grad_output', grad_output, (rows, channels, ho, wo), primal_x)
            _pipeline_tensor('out', out, primal_x.shape, primal_x, output=True)
            _pipeline_storage((('primal_x', primal_x), ('grad_output', grad_output)), (('out', out),))
        with torch.cuda.device(primal_x.device):
            self._pipeline_pool_bwd_kernel[(self._pipeline_cdiv(primal_x.numel(), 256),)](
                grad_output, out, primal_x.numel(), height, width, ho, wo, 256,
                num_warps=4)


    def _ce(self, logits, vector, *, Fuse, out, second):
        if logits.ndim != 2 or logits.shape[1] < 1:
            raise ValueError('CE logits must be [Fuse*B, positive_classes]')
        batch = _pipeline_batch(logits, Fuse)
        n, classes = logits.shape
        columns = self._pipeline_next_power_of_2(classes)
        if columns > 65536:
            raise ValueError('CE row exceeds this single-CTA class limit (65536)')
        if self.validate:
            _pipeline_tensor('logits', logits, logits.shape, logits)
            _pipeline_tensor('tangent' if second else 'target', vector,
                    logits.shape if second else (n,), logits, integer=not second)
            _pipeline_tensor('out', out, logits.shape, logits, output=True)
            _pipeline_storage((('logits', logits), ('tangent' if second else 'target', vector)),
                     (('out', out),))
        # Pack small CE rows in a CTA, avoiding a whole block per ten classes.
        rows = min(16, max(1, 128 // columns))
        items = rows * columns
        warps = 1 if items <= 32 else 2 if items <= 64 else 4 if items <= 2048 else 8
        with torch.cuda.device(logits.device):
            self._pipeline_ce_kernel[(self._pipeline_cdiv(n, rows),)](
                logits, vector if second else logits, logits if second else vector, out,
                n, classes, batch, second, rows, columns, num_warps=warps)


    @torch.no_grad()
    def ce_bwd(self, logits, target, *, Fuse, out):
        """Mean CE gradient per model; target must lie in [0, classes)."""
        return self._ce(logits, target, Fuse=Fuse, out=out, second=False)


    @torch.no_grad()
    def ce_double_bwd(self, logits, tangent, *, Fuse, out):
        """Softmax Hessian-vector product divided by each model's B."""
        return self._ce(logits, tangent, Fuse=Fuse, out=out, second=True)


    @torch.no_grad()
    def linear13(self, primal_x, tangent_x, weight, bias, *, old_grad_output,
                 dd_weight, dd_bias, fuse_mask_list,
                 out_primal, out_tangent, out_correction):
        total, batch, new, old, new_start, old_start = _pipeline_roles(primal_x, fuse_mask_list)
        _, classes, features = _pipeline_linear_geometry(primal_x, weight, total, out_primal)
        old_shape = (old * batch, *primal_x.shape[1:])
        if self.validate:
            for name, tensor, shape, output in (
                ('primal_x', primal_x, primal_x.shape, False),
                ('weight', weight, weight.shape, False),
                ('tangent_x', tangent_x, old_shape, False),
                ('old_grad_output', old_grad_output, (old * batch, classes), False),
                ('out_primal', out_primal, (total * batch, classes), True),
                ('out_tangent', out_tangent, (old * batch, classes), True),
                ('out_correction', out_correction, old_shape, True),
            ):
                _pipeline_tensor(name, tensor, shape, primal_x, output=output)
            for name, tensor, size in (
                ('bias', bias, total * classes),
                ('dd_weight', dd_weight, old * classes * features),
                ('dd_bias', dd_bias, old * classes),
            ):
                if tensor is not None:
                    if tensor.numel() != size:
                        raise ValueError(f'{name} must contain {size} elements')
                    _pipeline_tensor(name, tensor, tensor.shape, primal_x)
            _pipeline_storage((('primal_x', primal_x), ('tangent_x', tangent_x), ('weight', weight),
                      ('bias', bias), ('old_grad_output', old_grad_output),
                      ('dd_weight', dd_weight), ('dd_bias', dd_bias)),
                     (('out_primal', out_primal), ('out_tangent', out_tangent),
                      ('out_correction', out_correction)))

        x = primal_x.view(total, batch, features)
        w = weight.view(total, classes, features)
        yp = out_primal.view(total, batch, classes).narrow(0, new_start, new)
        yt = out_tangent.view(old, batch, classes)
        corr = out_correction.view(old, batch, features)
        torch.bmm(x.narrow(0, new_start, new),
                  w.narrow(0, new_start, new).transpose(1, 2), out=yp)
        if bias is not None:
            yp.add_(bias.view(total, classes).narrow(0, new_start, new).unsqueeze(1))
        torch.bmm(tangent_x.view(old, batch, features),
                  w.narrow(0, old_start, old).transpose(1, 2), out=yt)
        if dd_weight is None:
            corr.zero_()
        else:
            dw = dd_weight.view(old, classes, features)
            # beta=1 accumulates the second DBWD term directly into yt.
            torch.baddbmm(yt, x.narrow(0, old_start, old), dw.transpose(1, 2),
                         beta=1, alpha=1, out=yt)
            torch.bmm(old_grad_output.view(old, batch, classes), dw, out=corr)
        if dd_bias is not None:
            yt.add_(dd_bias.view(old, classes).unsqueeze(1))


    @torch.no_grad()
    def linear_bwd(self, primal_x, weight, grad_output, *, Fuse,
                   out_grad_input, out_grad_weight, out_grad_bias):
        batch, classes, features = _pipeline_linear_geometry(primal_x, weight, Fuse, grad_output)
        if self.validate:
            for name, tensor, shape, output in (
                ('primal_x', primal_x, primal_x.shape, False),
                ('weight', weight, weight.shape, False),
                ('grad_output', grad_output, (Fuse * batch, classes), False),
                ('out_grad_input', out_grad_input, primal_x.shape, True),
                ('out_grad_weight', out_grad_weight, weight.shape, True),
            ):
                _pipeline_tensor(name, tensor, shape, primal_x, output=output)
            if out_grad_bias is not None:
                if out_grad_bias.numel() != Fuse * classes:
                    raise ValueError('out_grad_bias must contain Fuse*classes elements')
                _pipeline_tensor('out_grad_bias', out_grad_bias, out_grad_bias.shape, primal_x, output=True)
            _pipeline_storage((('primal_x', primal_x), ('weight', weight), ('grad_output', grad_output)),
                     (('out_grad_input', out_grad_input), ('out_grad_weight', out_grad_weight),
                      ('out_grad_bias', out_grad_bias)))
        x = primal_x.view(Fuse, batch, features)
        w = weight.view(Fuse, classes, features)
        go = grad_output.view(Fuse, batch, classes)
        torch.bmm(go, w, out=out_grad_input.view(Fuse, batch, features))
        torch.bmm(go.transpose(1, 2), x, out=out_grad_weight.view(Fuse, classes, features))
        if out_grad_bias is not None:
            torch.sum(go, dim=1, out=out_grad_bias.view(Fuse, classes))


def _ensure_kernel_package_path(package):
    """Find the package from utils_flex.py's location, independent of cwd."""
    relative = package.replace('.', '/')
    root = next((parent for parent in Path(__file__).resolve().parents
                 if (parent / relative).is_dir()), None)
    if root is not None and str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _kernel_module_name(args, attribute, suffix):
    """Use an explicit module unchanged, otherwise resolve under the package."""
    name = getattr(args, attribute, None)
    if name is not None:
        return name
    package = getattr(args, 'kernel_package', None) or 'networks.grouped_kernels'
    return package + '.' + suffix


def _make_conv13_adapter(args):
    return _Conv13Adapter(
        module=_kernel_module_name(args, 'conv13_module', 'flexconv13_triton'),
        tune=args.conv13_tune, precision=args.conv13_precision,
        fwd_precision=args.conv13_fwd_precision, workspace_mb=args.conv13_workspace_mb,
        fwd_workspace_mb=args.conv13_fwd_workspace_mb,
        fwd_algorithm=args.conv13_fwd_algorithm, dbwd_algorithm=args.conv13_dbwd_algorithm,
        rounds=args.conv13_tune_rounds, iterations=args.conv13_tune_iters,
        validate=args.ops_validate)


def _make_norm_adapter(args, *, include_bwd=True):
    module = importlib.import_module(_kernel_module_name(args, 'norm13_module', 'flexnorm13'))
    # A hybrid Norm13 override leaves Stage 2+4 with the base provider.
    module24 = module
    if include_bwd:
        module24 = importlib.import_module(_kernel_module_name(args, 'norm24_module', 'flexnorm24'))
    common = dict(stats=args.norm_stats, schedule=args.norm_schedule)
    config13 = module.KernelConfig(rows=args.norm13_rows,
        num_warps=args.norm13_warps, dot=args.norm13_dot, **common)
    config_bwd = module24.KernelConfig(rows=args.norm_bwd_rows,
        num_warps=args.norm_bwd_warps, **common)
    return _NormAdapter(module, module24=module24, config13=config13, config_bwd=config_bwd,
                        validate=args.ops_validate)


def build_flex_ops(args):
    """Build the explicitly selected backend using the existing main CLI flags.

    Return (ops, reference_bool). The flag retains the main's model-selection
    semantics: reference with an optimized override is still a reference model
    with hybrid operators, while complete Triton and custom providers are not.
    Native Conv24 is explicitly left to the model via conv_bwd=None; this
    builder owns no Conv24 options or route state. No unavailable or failed
    native path silently becomes a reference path.
    """
    _ensure_kernel_package_path(
        getattr(args, 'kernel_package', None) or 'networks.grouped_kernels')
    if args.fusion_ops == 'triton':
        args.conv13_backend = args.norm13_backend = 'triton'
        conv13 = _make_conv13_adapter(args)
        norm = _make_norm_adapter(args)
        return FlexOps(conv13_adapter=conv13, norm13_adapter=norm,
                       norm_bwd_adapter=norm,
                       kernel_module=norm.module, validate=args.ops_validate), False

    spec = args.fusion_ops or 'reference'
    reference = spec == 'reference'
    if reference:
        base = _TorchReferenceOps()
    else:
        if ':' not in spec:
            raise ValueError('--fusion-ops must be triton, reference or module:factory')
        module_name, symbol = spec.rsplit(':', 1)
        base = getattr(importlib.import_module(module_name), symbol)()
    conv13 = _make_conv13_adapter(args) if args.conv13_backend == 'triton' else None
    norm13 = _make_norm_adapter(args, include_bwd=False) if args.norm13_backend == 'triton' else None
    # Deliberately leave Stage24 on base in hybrid mode, as the previous CLI did.
    return FlexOps(base, conv13_adapter=conv13, norm13_adapter=norm13,
                   validate=args.ops_validate), reference
