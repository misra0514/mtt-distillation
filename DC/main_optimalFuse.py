"""DC/DSA with persistent f_first Stage 1+3 and Stage 2+4 scheduling.

Install this main as DC/main_optimalFuse.py, merge Conv_Flexfuse into
networks/networks_Fuse.py, and keep shared helpers in the root utils_flex.py.
Keep the existing utils_dc.py, networks/ and operator modules.
main uses one shared FlexOps instance; ConvNet-specific
workspace and differentiation helpers are contained in the Conv_Flexfuse class.

Correctness run (explicit, slow PyTorch operators):
    python main_fused.py --fusion-ops reference --AccTest --Fuse 4 --ipc 10

Complete supplied Stage13/Stage24 provider:
    python main_fused.py --fusion-ops triton --Fuse 4 --ipc 10 --device cuda \
        --use-barrier --split-fwd-barrier

Conv24 uses the separate flexconv24 entry over the existing grouped_conv_bwd
launchers. Native paths write preallocated outpu。ts; Torch paths retain their
native output allocation and copy to the supplied buffers.
The final Conv bwd2 correction is added externally in steady-state and drain.

An existing zero-argument provider factory is also accepted as module:factory.

Use the supplied Conv13 Triton kernels with any base provider:
    python main_fused.py --fusion-ops reference --conv13-backend triton \
        --device cuda --AccTest --Fuse 4 --ipc 10
This is explicitly HYBRID when the base provider is reference. Add
--norm13-backend triton for a separate Norm13 integration check, or select
--fusion-ops triton to use all ten supplied steady-state operator interfaces.

Small end-to-end test without the dataset (project imports are still required):
    python main_fused.py --self-test --Fuse 4

Schedule for every outer loop: prime12(A,class0), repeat 13 -> 24 with
alternating contiguous cohorts, drain34, then ONE shared-image SGD step.
The loss is summed over classes and averaged over the F independent models.
No weights or synthetic images change while a task is pending. This preserves
the attached main's optimizer semantics; it is not an asynchronous half-update.
Reference timings describe the reference implementation, not fused GPU speed.

Normal native runs emit only aggregate [CORE] runtime and peak allocated memory.
Core timing always synchronizes CUDA before and after class-work; setup, image
SGD, student training, warmup and evaluation are excluded. Use --verbose for
immediate first-use stage and outer-loop progress, plus one final plan/route/
cache report. --split-fwd-barrier adds per-stage measured totals. --warmup-iters
defaults to the original three complete training iterations; zero reports
cold_runtime because first-use compilation/tuning is included. Iteration is
inclusive: --Iteration=1 measures iterations 0 and 1. --Fuse is the even total
model count (2 means 1+1).
"""
from __future__ import annotations

import argparse
import copy
import importlib
import random
import sys
import time
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from networks.networks_Fuse import Conv_Flexfuse
from utils_flex import build_flex_ops, _kernel_module_name


def _load_dc_project():
    """Resolve the original project only for dataset training, not self-test."""
    root = next((p for p in Path(__file__).resolve().parents
                 if (p / 'utils_dc.py').is_file() and (p / 'networks').is_dir()), None)
    if root is None:
        raise RuntimeError('Place main at DC/main_optimalFuse.py inside the project containing '
                           'utils_dc.py, utils_flex.py and networks/.')
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = importlib.import_module('utils_dc')
    names = ('get_loops', 'get_dataset', 'get_network', 'get_eval_pool',
             'evaluate_synset', 'get_daparam', 'match_loss', 'get_time',
             'TensorDataset', 'epoch', 'DiffAugment', 'ParamDiffAug')
    for name in names:
        globals()['_get_original_network' if name == 'get_network' else name] = getattr(module, name)


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _synchronize_device(args):
    if torch.device(args.device).type == 'cuda':
        torch.cuda.synchronize(args.device)


def report_flex_ops(ops, model):
    """Report shared operator caches and this model's Conv24 routes."""
    if ops.has_conv13:
        for index, plan in enumerate(ops.conv13_plan_info()):
            print(f'[CONV13 PLAN {index}] {plan}')
        print(f'[CONV13 CACHE] {ops.conv13_cache_info()}')
    for index, route in enumerate(model.conv24_route_info()):
        print(f'[CONV24 ROUTE {index}] {route}')
    if ops.has_norm:
        print(f'[NORM CACHE] {ops.norm_cache_info()}')


@contextmanager
def stage_timer(args, stats, name):
    """Keep measured totals separate from optional first-use diagnostics."""
    enabled = stats is not None and args.use_barrier and args.split_fwd_barrier
    trace = False
    if getattr(args, 'verbose', False):
        seen = getattr(args, '_startup_stages', None)
        if seen is None:
            seen = args._startup_stages = set()
        trace = name not in seen
    if not enabled and not trace:
        yield
        return
    if trace:
        context = ' '.join(str(getattr(args, key, ''))
                           for key in ('_progress_context', '_progress_task')).strip()
        print(f'[STARTUP] {name} start (sync-before)' + (f' | {context}' if context else ''), flush=True)
    try:
        _synchronize_device(args)
        started = time.perf_counter()
        if trace:
            print(f'[STARTUP] {name} running', flush=True)
        yield
        if trace:
            print(f'[STARTUP] {name} sync-after', flush=True)
        _synchronize_device(args)
        elapsed = time.perf_counter() - started
        if enabled:
            stats[name] = stats.get(name, 0.0) + elapsed
    except BaseException as error:
        # Do not wait for outstanding GPU work while handling Ctrl-C/errors.
        if trace:
            status = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
            print(f'[STARTUP] {name} {status}', flush=True)
        raise
    if trace:
        seen.add(name)
        print(f'[STARTUP] {name} done | elapsed={elapsed:.6f}s (includes first-use work)', flush=True)


class FusedLogitsWrapper(nn.Module):
    """Expose native-autograd logits while sharing the student's Parameters."""

    def __init__(self, net):
        super().__init__()
        if not callable(getattr(net, 'forward_autograd', None)):
            raise RuntimeError(
                'Conv_Flexfuse.forward_autograd() is required for student training. '
                'Update DC/main_optimalFuse.py and the Conv_Flexfuse class in '
                'networks/networks_Fuse.py from the same update package.')
        self.net = net

    def forward(self, x):
        return self.net.forward_autograd(x)


def ordered_parameters(net):
    pack = net.get_weight_pack()
    result = [b[k] for b in pack['blocks']
              for k in ('convw', 'convb', 'normw', 'normb')]
    return result + [pack['head']['linw'], pack['head']['linb']]


def canonical_parameter_shapes(net):
    """The original single-model DC shapes, independent of packed Linear rank."""
    params = ordered_parameters(net)
    if any(p is None for p in params):
        raise ValueError('This DC driver expects the original 14 affine parameters')
    shapes = [(p.shape[0] // net.Fuse, *p.shape[1:]) for p in params[:12]]
    shapes.extend(((net.num_classes, params[12].numel() // (net.Fuse * net.num_classes)),
                   (net.num_classes,)))
    return shapes


def align_parameter_grads(gradients, net, mask=None):
    """Normalize ordinary helper outputs to the actual compact weight shapes.

    Some legacy Linear helpers return [J*K,I] even for a [J,K,I] weight.
    Matching seeds must ultimately have the physical weight shape for13/drain.
    Only parameter tensors are reshaped; this never repacks activation tapes.
    """
    weights = ordered_parameters(net) if mask is None else net.ordered_weight_tensors(
        net.weight_pack_view(net.get_weight_pack(), tuple(mask).index(1), sum(mask), net.Fuse))
    if len(gradients) != len(weights):
        raise ValueError('Unexpected gradient count')
    result = []
    for grad, weight in zip(gradients, weights):
        if grad is None or weight is None or grad.numel() != weight.numel():
            raise ValueError('Parameter gradients must match the compact cohort weights')
        result.append(grad if tuple(grad.shape) == tuple(weight.shape) else grad.reshape_as(weight))
    return result


@torch.no_grad()
def load_cohort_weights(cohort, networks):
    """Direct writes to fixed model slots; no concatenated weight temporary."""
    if len(networks) != cohort.Fuse:
        raise ValueError('One independent network is required for each physical slot')
    source_lists = [ordered_parameters(net) for net in networks]
    for index, destination in enumerate(ordered_parameters(cohort)):
        sources = [params[index] for params in source_lists]
        if destination is None:
            if any(src is not None for src in sources):
                raise ValueError('Parameter presence differs between packed and independent models')
            continue
        if any(src is None for src in sources):
            raise ValueError('Missing independent-network parameter')
        shape = tuple(sources[0].shape)
        if destination.numel() != len(networks) * sources[0].numel():
            raise ValueError(f'Invalid packed parameter {index}: {destination.shape}')
        slots = destination.view(len(networks), *shape)
        for slot, source in zip(slots.unbind(0), sources):
            if tuple(source.shape) != shape:
                raise ValueError('Independent model shapes differ')
            slot.copy_(source.detach())


class ClassInputBuffers:
    """Small reusable boundary buffers; activations live in the network workspace."""
    def __init__(self, lanes, ipc, batch_real, image_syn):
        shape = tuple(image_syn.shape[1:])
        self.lanes, self.ipc, self.batch_real = lanes, ipc, batch_real
        options = {'device': image_syn.device, 'dtype': image_syn.dtype}
        self.prime_syn = torch.empty((lanes * ipc, *shape), **options)
        self.real = torch.empty((lanes * batch_real, *shape), **options)
        self.real_target = torch.empty(lanes * batch_real, device=image_syn.device, dtype=torch.long)
        # The two cohorts never need the same target allocation concurrently.
        self.targets = [torch.empty(lanes * ipc, device=image_syn.device, dtype=torch.long)
                        for _ in range(2)]
        self.class_gradient = torch.empty((ipc, *shape), **options)


def gradient_matching_seeds(gw_syn, gw_real, base_shapes, lanes, args):
    """Differentiate sum_lane match_loss / GLOBAL F, exactly once."""
    if len(gw_syn) != len(base_shapes) or len(gw_real) != len(base_shapes):
        raise RuntimeError('Unexpected first-backward parameter count')
    for gs, gr, shape in zip(gw_syn, gw_real, base_shapes):
        size = lanes * int(np.prod(shape))
        if gs is None or gr is None or gs.numel() != size or gr.numel() != size:
            raise RuntimeError(f'Invalid gradient for {lanes} lanes with base shape {shape}')
    with torch.enable_grad():
        leaves = [grad.detach().requires_grad_(True) for grad in gw_syn]
        loss = None
        for lane in range(lanes):
            gs = [grad.view(lanes, *shape)[lane] for grad, shape in zip(leaves, base_shapes)]
            gr = [grad.detach().view(lanes, *shape)[lane]
                  for grad, shape in zip(gw_real, base_shapes)]
            term = match_loss(gs, gr, args)
            loss = term if loss is None else loss + term
        loss = loss / args.Fuse
        seeds = torch.autograd.grad(loss, leaves, allow_unused=True)
        # Only compact parameter seeds are materialized here, never primal tape.
        # Legacy bootstrap/drain helpers also accept these explicit zero seeds.
        seeds = [torch.zeros_like(grad) if seed is None else seed.detach().contiguous()
                 for seed, grad in zip(seeds, gw_syn)]
    return seeds, loss.detach()


def serial_lane_reference(net, real, syn, labels_real, labels_syn, base_shapes, args):
    """Independent pure-PyTorch autograd oracle, including the matching loss.

    This does not call the manual backward, double backward or fusion kernels.
    Its derivative is with respect to the augmented synthetic input. DSA's VJP
    is applied separately by accumulate_class_gradient, as in the real flow.
    """
    weights = net.get_weight_pack()
    params = ordered_parameters(net)
    if any(p is None for p in params):
        raise ValueError('This DC driver expects the original 14 affine parameters')
    eps = tuple(float(getattr(getattr(net, f'norm{i}'), 'eps', 1e-5)) for i in (1, 2, 3))
    with torch.enable_grad():
        real_logits = net.torch_forward_from_pack(real.detach(), weights, 1, eps)
        real_loss = functional.cross_entropy(real_logits, labels_real)
        real_grads = [g.detach() for g in torch.autograd.grad(real_loss, params)]
        reference_input = syn.detach().requires_grad_(True)
        syn_logits = net.torch_forward_from_pack(reference_input, weights, 1, eps)
        syn_grads = torch.autograd.grad(functional.cross_entropy(syn_logits, labels_syn),
                                       params, create_graph=True)
        # Restore ordinary DC Linear [K,I]/[K] shapes even if the model stores
        # an explicit size-one Fuse axis. Row-wise cosine matching depends on it.
        gs = [grad.reshape(shape) for grad, shape in zip(syn_grads, base_shapes)]
        gr = [grad.reshape(shape) for grad, shape in zip(real_grads, base_shapes)]
        loss = match_loss(gs, gr, args) / args.Fuse
        dx = torch.autograd.grad(loss, reference_input)[0]
    return dx.detach(), loss.detach()


def prepare_class_task(model, networks, class_id, syn_destination, image_syn,
                       label_syn, get_images, base_shapes, args, inputs, *, cohort):
    """Write FF inputs directly to their destination and compute real gradients."""
    lanes = len(networks)
    if tuple(syn_destination.shape) != (lanes * args.ipc, *image_syn.shape[1:]):
        raise ValueError('Synthetic destination must be compact f_first [lanes*ipc,C,H,W]')
    start = class_id * args.ipc
    labels_one = label_syn.narrow(0, start, args.ipc)
    target = inputs.targets[cohort]
    augmentation_links = []
    reference_dx = torch.empty(syn_destination.shape, dtype=image_syn.dtype, device='cpu') if args.AccTest else None
    reference_loss = torch.zeros((), dtype=image_syn.dtype) if args.AccTest else None
    real_count = None
    for lane, net in enumerate(networks):
        real = get_images(class_id, args.batch_real)
        if real_count is None:
            real_count = len(real)
            if not 0 < real_count <= inputs.batch_real:
                raise ValueError('Invalid sampled real batch size')
        elif len(real) != real_count:
            raise ValueError('All lanes of a class need the same real batch size')
        original = image_syn.narrow(0, start, args.ipc)
        syn = original
        if args.dsa:
            seed = int(np.random.randint(0, 2**31 - 1))
            real = DiffAugment(real, args.dsa_strategy, seed=seed, param=args.dsa_param)
            # Shared images stay unchanged until EVERY task has drained.
            syn = DiffAugment(original, args.dsa_strategy, seed=seed, param=args.dsa_param)
            augmentation_links.append((syn, original))
        real_labels = inputs.real_target.narrow(0, lane * real_count, real_count)
        syn_labels = target.narrow(0, lane * args.ipc, args.ipc)
        with torch.no_grad():
            real_labels.fill_(class_id)
            syn_labels.copy_(labels_one)
            inputs.real.narrow(0, lane * real_count, real_count).copy_(real.detach())
            syn_destination.narrow(0, lane * args.ipc, args.ipc).copy_(syn.detach())
        if args.AccTest:
            dx, loss = serial_lane_reference(net, real, syn, real_labels, syn_labels,
                                             base_shapes, args)
            reference_dx.narrow(0, lane * args.ipc, args.ipc).copy_(dx.cpu())
            reference_loss.add_(loss.cpu())
    with torch.no_grad():
        real = inputs.real.narrow(0, 0, lanes * real_count)
        real_tape = model(real)[1]
        gw_real = model.run_first_bwd(real_tape, inputs.real_target.narrow(0, 0, lanes * real_count),
                                     Fuse=lanes)[-1]
        gw_real = align_parameter_grads(gw_real, model)
    # No real tape is retained across the mixed stages.
    return {'class_id': class_id, 'cohort': cohort, 'labels': target,
            'gw_real': gw_real, 'augmentation_links': augmentation_links,
            'reference_dx': reference_dx, 'reference_loss': reference_loss}


def accumulate_class_gradient(task, dx, image_syn, lanes, args, *, scratch=None):
    expected = (lanes * args.ipc, *image_syn.shape[1:])
    if tuple(dx.shape) != expected:
        raise RuntimeError(f'FF input gradient shape {tuple(dx.shape)} != {expected}')
    if args.AccTest:
        reference = task.pop('reference_dx').to(dx.device)
        torch.testing.assert_close(dx, reference, rtol=args.check_rtol, atol=args.check_atol)
        reference_norm = reference.norm().item()
        relative = (dx - reference).norm().item() / max(reference_norm, 1e-30)
        # An absolute tolerance handles the near-zero-gradient case.
        if reference_norm > args.check_atol and relative > args.check_rtol:
            raise AssertionError(f'Input gradient relative L2 error {relative:.6e}')
        torch.testing.assert_close(task['loss'].cpu(), task.pop('reference_loss'),
                                   rtol=args.check_rtol, atol=args.check_atol)
        print(f"[CHECK] class={task['class_id']} cohort={task['cohort']} rel_l2={relative:.6e}")
    if scratch is None:
        scratch = torch.empty_like(image_syn[:args.ipc])
    if args.dsa:
        scratch.zero_()
        for lane, (augmented, original) in enumerate(task.pop('augmentation_links')):
            grad = torch.autograd.grad(augmented, original,
                                      grad_outputs=dx.narrow(0, lane * args.ipc, args.ipc),
                                      allow_unused=False)[0]
            with torch.no_grad():
                scratch.add_(grad)
    else:
        with torch.no_grad():
            torch.sum(dx.view(lanes, args.ipc, *image_syn.shape[1:]), dim=0, out=scratch)
    # Matching seeds already contain 1/F; do not average across lanes again.
    with torch.no_grad():
        image_syn.grad.narrow(0, task['class_id'] * args.ipc, args.ipc).add_(scratch)
    return task['loss']


def interleaved_class_gradients(model, workspace, cohort_models, cohort_networks,
                                image_syn, label_syn, get_images, base_shapes,
                                num_classes, args, stats, *, ops, inputs):
    """Complete one fixed-image outer loop; return with an empty reusable pool."""
    # A pending cohort crosses class boundaries. Keep the local pool alive
    # through drain, then drop it on return before the caller stops timing.
    if workspace is None:
        workspace = model.allocate_fused_workspace(args.ipc)
    if workspace.phase != 'empty':
        raise RuntimeError('An outer loop must start after the preceding drain/reset')
    if num_classes < 1:
        raise ValueError('At least one class is required')
    lanes = args.Fuse // 2
    masks = ((1,) * lanes + (0,) * lanes, (0,) * lanes + (1,) * lanes)
    pending = None
    loss = torch.zeros((), device=image_syn.device, dtype=image_syn.dtype)
    for class_id in range(num_classes):
        for cohort, (ordinary_model, members) in enumerate(zip(cohort_models, cohort_networks)):
            if getattr(args, 'verbose', False):
                args._progress_task = f'class={class_id} cohort={cohort}'
            mask = masks[cohort]
            destination = inputs.prime_syn if pending is None else workspace.new_input(mask)
            with stage_timer(args, stats, 'prepare_real'):
                current = prepare_class_task(ordinary_model, members, class_id, destination,
                                             image_syn, label_syn, get_images, base_shapes,
                                             args, inputs, cohort=cohort)
            current['mask'] = mask
            if pending is None:
                with stage_timer(args, stats, 'prime12'), torch.no_grad():
                    tape = ordinary_model(destination)[1]
                    state, acts, dweights, gradients = ordinary_model.run_first_bwd(
                        tape, current['labels'], Fuse=lanes)
                    # First task occupies A; the next13 therefore has B as new.
                    workspace.seed_old(tape, acts, state, fuse_mask_list=masks[1])
                    del tape, state, acts, dweights
            else:
                with stage_timer(args, stats, 'stage13'):
                    model.run_fused_fwd_double_bwd(destination, workspace,
                        pending.pop('seeds'), mask, ops=ops)
                with stage_timer(args, stats, 'stage24'):
                    result = model.run_fused_bwd(workspace, current['labels'], mask, ops=ops)
                    gradients, dx_pending = result[3], result[4]
                    del result
                # Consume the borrowed old dx before any subsequent24 can overwrite it.
                with stage_timer(args, stats, 'accumulate'):
                    loss.add_(accumulate_class_gradient(pending, dx_pending, image_syn,
                              lanes, args, scratch=inputs.class_gradient))
                del pending, dx_pending
            # Consume borrowed parameter gradients now; only independent seeds survive.
            with stage_timer(args, stats, 'matching'):
                gradients = align_parameter_grads(gradients, model, mask)
                current['seeds'], current['loss'] = gradient_matching_seeds(
                    gradients, current.pop('gw_real'), base_shapes, lanes, args)
            del gradients
            current.pop('labels')
            pending = current
    # The final task has completed12, but has NOT completed3. Drain34, not4.
    with stage_timer(args, stats, 'drain34'):
        dx_pending = model.run_fused_drain(workspace, pending.pop('seeds'), pending['mask'])
        loss.add_(accumulate_class_gradient(pending, dx_pending, image_syn,
                  lanes, args, scratch=inputs.class_gradient))
    del pending, dx_pending
    workspace.reset_after_drain()
    return loss


def network_train_once(net, optimizer_net, criterion, image_syn, label_syn, args):
    image_syn_train = image_syn.detach().clone()
    label_syn_train = label_syn.detach().clone()
    loader = torch.utils.data.DataLoader(TensorDataset(image_syn_train, label_syn_train),
                                        batch_size=args.batch_train, shuffle=True, num_workers=0)
    net.train()
    for _ in range(args.inner_loop):
        epoch('train', loader, net, optimizer_net, criterion, args, aug=args.dsa)


def _parse_bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', '1', 'yes'):
        return True
    if value.lower() in ('false', '0', 'no'):
        return False
    raise argparse.ArgumentTypeError('Use true or false')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--fusion-ops', default='triton',
                        help='triton (complete supplied provider), reference, or module:factory')
    parser.add_argument('--kernel-package', default='networks.grouped_kernels',
                        help='package containing the supplied kernels, e.g. networks.grouped_kernels')
    parser.add_argument('--ops-validate', action=argparse.BooleanOptionalAction, default=False,
                        help='repeat complete low-level alias/metadata checks; AccTest/self-test enable this')
    parser.add_argument('--norm13-backend', choices=['base', 'triton'], default='base')
    parser.add_argument('--norm13-module', default=None,
                        help='explicit Norm13 module; default: <kernel-package>.flexnorm13')
    parser.add_argument('--norm24-module', default=None,
                        help='explicit Norm24 module; default: <kernel-package>.flexnorm24')
    parser.add_argument('--norm13-rows', type=int, choices=[1, 2, 4, 8, 16, 32], default=1)
    parser.add_argument('--norm13-warps', type=int, choices=[1, 2, 4, 8], default=4)
    parser.add_argument('--norm13-dot', choices=['projected', 'moments'], default='projected')
    parser.add_argument('--norm-bwd-rows', type=int, choices=[1, 2, 4, 8, 16, 32], default=1)
    parser.add_argument('--norm-bwd-warps', type=int, choices=[1, 2, 4, 8], default=4)
    parser.add_argument('--norm-stats', choices=['centered', 'shifted'], default='centered')
    parser.add_argument('--norm-schedule', choices=['interleave', 'group'], default='interleave')
    parser.add_argument('--conv-bwd-module', default=None,
                        help='explicit Conv24 module; default: <kernel-package>.flexconv24')
    parser.add_argument('--conv-bwd-algorithm', default='auto')
    parser.add_argument('--conv-bwd-precision', choices=['ieee', 'tf32', 'tf32x3'], default=None)
    parser.add_argument('--conv-bwd-dx-schedule', default=None)
    parser.add_argument('--conv-bwd-dw-schedule', default=None)
    parser.add_argument('--conv13-backend', choices=['base', 'triton'], default='base',
                        help='override only Conv13 with the adapted separate-output kernels')
    parser.add_argument('--conv13-module', default=None,
                        help='explicit Conv13 module; default: <kernel-package>.flexconv13_triton')
    parser.add_argument('--conv13-tune', action=argparse.BooleanOptionalAction, default=True,
                        help='measure original serial/fused candidates once per workload during warmup')
    parser.add_argument('--conv13-precision', choices=['ieee', 'tf32', 'tf32x3'], default=None,
                        help='default: tf32x3 with use-tc, ieee with no-use-tc')
    parser.add_argument('--conv13-fwd-precision', choices=['ieee', 'tf32', 'tf32x3'], default=None)
    parser.add_argument('--conv13-workspace-mb', type=float, default=128)
    parser.add_argument('--conv13-fwd-workspace-mb', type=float, default=256)
    parser.add_argument('--conv13-fwd-algorithm', default='auto')
    parser.add_argument('--conv13-dbwd-algorithm', default='auto')
    parser.add_argument('--conv13-tune-rounds', type=int, default=5)
    parser.add_argument('--conv13-tune-iters', type=int, default=3)
    parser.add_argument('--self-test', action='store_true', help='small DC+DSA pipeline test, no project/data needed')
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda or cuda:N')
    parser.add_argument('--method', choices=['DC', 'DSA'], default='DC')
    parser.add_argument('--dataset', default='CIFAR10')
    parser.add_argument('--model', choices=['ConvNet'], default='ConvNet')
    parser.add_argument('--ipc', type=int, default=1)
    parser.add_argument('--eval_mode', default='S')
    parser.add_argument('--num_exp', type=int, default=5)
    parser.add_argument('--num_eval', type=int, default=20)
    parser.add_argument('--epoch_eval_train', type=int, default=300)
    parser.add_argument('--Iteration', type=int, default=1000, help='inclusive measured iterations 0..Iteration')
    parser.add_argument('--warmup-iters', type=int, default=3,
                        help='complete training iterations before measurement (default: 3); '
                             '0 includes cold compilation/tuning and reports cold_runtime')
    parser.add_argument('--lr_img', type=float, default=0.1)
    parser.add_argument('--lr_net', type=float, default=0.01)
    parser.add_argument('--batch_real', type=int, default=256)
    parser.add_argument('--batch_train', type=int, default=256)
    parser.add_argument('--init', choices=['noise', 'real'], default='noise')
    parser.add_argument('--dsa_strategy', default='None')
    parser.add_argument('--data_path', default='./data')
    parser.add_argument('--save_path', default='result')
    parser.add_argument('--dis_metric', default='ours')
    parser.add_argument('--Fuse', type=int, default=2,
                        help='total independent model count; even >=2, split equally between two cohorts')
    parser.add_argument('--net-width', type=int, default=128)
    parser.add_argument('--v_fuse', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--preallocate', action=argparse.BooleanOptionalAction, default=True,
                        help='reuse model workspace across outer loops (default). '
                             '--no-preallocate builds one inside each timed outer loop. '
                             'DC input buffers and kernel scratch policies are unchanged.')
    parser.add_argument('--use-tc', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--use-barrier', action=argparse.BooleanOptionalAction, default=False,
                        help='compatibility flag; measured core timing always synchronizes CUDA')
    parser.add_argument('--split-fwd-barrier', action=argparse.BooleanOptionalAction, default=False,
                        help='synchronize and collect per-stage times; display with --verbose')
    parser.add_argument('--verbose', action='store_true',
                        help='show immediate first-use stage/outer progress, including warmup; '
                             'first-use diagnostics synchronize CUDA; show final plans/routes/cache')
    parser.add_argument('--skip-eval', '--skip_eval', dest='skip_eval',
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--AccTest', '--acc-test', nargs='?', const=True, type=_parse_bool, default=False)
    parser.add_argument('--check-rtol', type=float, default=3e-3)
    parser.add_argument('--check-atol', type=float, default=1e-5)
    parser.add_argument('--seed', type=int, default=None)
    return parser


def _execution_models(args, channel, classes, im_size, *, reference, dtype=torch.float32):
    common = dict(channel=channel, num_classes=classes, im_size=im_size,
                  net_width=args.net_width, v_fuse=args.v_fuse,
                  layout='f_f', use_tc=args.use_tc)
    def create(fuse):
        if reference:
            model = Conv_Flexfuse._reference_class()(Fuse=fuse, **common)
        else:
            model = Conv_Flexfuse(Fuse=fuse, **common)
        return model.to(device=args.device, dtype=dtype).train()
    model = create(args.Fuse)
    if args.fusion_ops == 'triton':
        model.configure_conv24(
            module=_kernel_module_name(args, 'conv_bwd_module', 'flexconv24'),
            algorithm=args.conv_bwd_algorithm, precision=args.conv_bwd_precision,
            dx_schedule=args.conv_bwd_dx_schedule, dw_schedule=args.conv_bwd_dw_schedule,
            validate=args.ops_validate)
    cohorts = [create(args.Fuse // 2) for _ in range(2)]
    return create, model, cohorts


def run_self_test(args, ops, reference_ops):
    """Two complete outer loops, including shared SGD and nonlinear DSA VJP."""
    global match_loss, DiffAugment
    _set_seed(47)
    args.ipc, args.batch_real, args.net_width = 2, 2, 2
    args.AccTest = True
    args.dsa_strategy, args.dsa_param = 'self_test', None
    pure_reference = (reference_ops and args.conv13_backend == 'base'
                      and args.norm13_backend == 'base')
    dtype = torch.float64 if pure_reference else torch.float32
    if pure_reference:
        args.check_rtol, args.check_atol = 3e-7, 3e-9
    match_loss = lambda gs, gr, _args: sum((a - b).square().sum() for a, b in zip(gs, gr))
    DiffAugment = lambda x, *a, **k: 0.8 * x + 0.05 * x.square()
    create, model, cohorts = _execution_models(args, 1, 2, (8, 8), reference=True, dtype=dtype)
    networks = [create(1) for _ in range(args.Fuse)]
    lanes = args.Fuse // 2
    members = [networks[:lanes], networks[lanes:]]
    image = torch.randn(4, 1, 8, 8, device=args.device, dtype=dtype, requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1], device=args.device, dtype=torch.long)
    real = [torch.randn(2, 1, 8, 8, device=args.device, dtype=dtype) for _ in range(2)]
    get_images = lambda c, n: real[c][:n]
    ws = model.allocate_fused_workspace(args.ipc) if args.preallocate else None
    pointers = tuple(t.data_ptr() for t in ws._owned) if ws is not None else None
    inputs = ClassInputBuffers(lanes, args.ipc, args.batch_real, image)
    base_shapes = canonical_parameter_shapes(networks[0])
    gradient = torch.zeros_like(image)
    optimizer = torch.optim.SGD([image], lr=1e-3, momentum=0.5)
    for outer in range(2):
        args.dsa = bool(outer)
        load_cohort_weights(model, networks)
        for cohort, group in zip(cohorts, members):
            load_cohort_weights(cohort, group)
        expected = torch.zeros_like(image)
        expected_loss = torch.zeros((), device=image.device, dtype=dtype)
        for c in range(2):
            for net in networks:
                original = image[c * args.ipc:(c + 1) * args.ipc]
                syn = DiffAugment(original) if args.dsa else original
                r = DiffAugment(real[c]) if args.dsa else real[c]
                target = labels[c * args.ipc:(c + 1) * args.ipc]
                dx, loss = serial_lane_reference(net, r, syn, target, target, base_shapes, args)
                if args.dsa:
                    dx = torch.autograd.grad(syn, original, grad_outputs=dx)[0]
                expected[c * args.ipc:(c + 1) * args.ipc].add_(dx)
                expected_loss.add_(loss)
        gradient.zero_()
        image.grad = gradient
        actual_loss = interleaved_class_gradients(model, ws, cohorts, members, image,
            labels, get_images, base_shapes, 2, args, None, ops=ops, inputs=inputs)
        torch.testing.assert_close(image.grad, expected, rtol=args.check_rtol, atol=args.check_atol)
        torch.testing.assert_close(actual_loss, expected_loss, rtol=args.check_rtol, atol=args.check_atol)
        if ws is not None and (ws.phase != 'empty' or pointers != tuple(t.data_ptr() for t in ws._owned)):
            raise AssertionError('Workspace was not reset in place after drain')
        optimizer.step()
        print(f'[SELF-TEST] outer={outer}, DSA={args.dsa}, gradient/loss passed, preallocate={args.preallocate}')
    print('[SELF-TEST] passed; no dataset or original project kernels were used for bootstrap/drain')
    return model


def _evaluate_and_save_preview(image_syn, label_syn, testloader, args, model_eval_pool,
                               accs_all_exps, exp, iteration, final, channel, classes,
                               im_size, mean, std):
    from torchvision.utils import save_image
    for model_eval in model_eval_pool:
        args.dc_aug_param = None if args.dsa else get_daparam(args.dataset, args.model, model_eval, args.ipc)
        args.epoch_eval_train = 1000 if args.dsa or args.dc_aug_param['strategy'] != 'none' else 300
        accs = []
        for it_eval in range(args.num_eval):
            net_eval = _get_original_network(model_eval, channel, classes, im_size).to(args.device)
            _, _, acc = evaluate_synset(it_eval, net_eval, image_syn.detach().clone(),
                                       label_syn.detach().clone(), testloader, args)
            accs.append(acc)
        # print(f'[EVAL] model={model_eval} iter={iteration} mean={np.mean(accs):.4f} std={np.std(accs):.4f}')
        if final:
            accs_all_exps[model_eval].extend(accs)
    visual = image_syn.detach().cpu().clone()
    for ch in range(channel):
        visual[:, ch].mul_(std[ch]).add_(mean[ch])
    visual.clamp_(0, 1)
    path = Path(args.save_path) / f'vis_{args.method}_{args.dataset}_{args.model}_{args.ipc}ipc_exp{exp}_iter{iteration}.png'
    save_image(visual, str(path), nrow=args.ipc)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.Fuse < 2 or args.Fuse % 2:
        parser.error('--Fuse is the total model count and must be even >=2: 2 means 1+1, 4 means 2+2')
    if min(args.ipc, args.batch_real, args.batch_train, args.num_exp, args.net_width) < 1 or args.Iteration < 0:
        parser.error('Batch sizes, experiment count and width must be positive; Iteration must be nonnegative')
    if args.warmup_iters < 0:
        parser.error('--warmup-iters must be nonnegative')
    if not args.fusion_ops and not args.self_test:
        parser.error('Choose --fusion-ops triton, reference or module:factory explicitly')
    args.device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if args.fusion_ops == 'triton':
        args.conv13_backend = args.norm13_backend = 'triton'
    if args.norm13_backend == 'triton' and torch.device(args.device).type != 'cuda':
        parser.error('The Triton Norm/provider requires --device cuda')
    if args.conv13_backend == 'triton':
        if torch.device(args.device).type != 'cuda':
            parser.error('--conv13-backend triton requires --device cuda (or a CUDA device selected by auto)')
        if (min(args.conv13_workspace_mb, args.conv13_fwd_workspace_mb) < 0
                or min(args.conv13_tune_rounds, args.conv13_tune_iters) < 1):
            parser.error('Conv13 workspace limits must be nonnegative; tuning counts must be positive')
        if not args.use_tc and any(p not in (None, 'ieee')
                                  for p in (args.conv13_precision, args.conv13_fwd_precision)):
            parser.error('--no-use-tc conflicts with non-IEEE Conv13 precision flags')
    if not args.use_tc and args.conv_bwd_precision not in (None, 'ieee'):
        parser.error('--no-use-tc conflicts with non-IEEE Conv backward precision')
    args.use_barrier = args.use_barrier or args.split_fwd_barrier
    if args.seed is not None or args.AccTest:
        _set_seed(42 if args.seed is None else args.seed)
    if args.AccTest or args.self_test:
        args.ops_validate = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    if not args.use_tc:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
    if not args.self_test:
        _load_dc_project()
    ops, reference_ops = build_flex_ops(args)
    if reference_ops:
        print('[OPS] ' + ('HYBRID: selected Conv13/Norm13 overrides=Triton; other operators/boundaries=PyTorch; '
                          'end-to-end timings are not fully optimized fusion performance'
                          if ops.has_conv13 or ops.has_norm else
                          'REFERENCE: correctness only; timings are not fused-kernel performance'))
    elif args.fusion_ops == 'triton' and args.verbose:
        print('[OPS] COMPLETE: Conv13, Norm13, Pool13, Linear13, CE2, CE1, Linear24, Pool24, Norm24, Conv24')
        print('[OPS] Norm24 uses its correction epilogue; Conv24 adds the correction externally. '
              'Drain also adds the final Conv correction externally.')
        print('[OPS] Conv24 uses a separate output interface over the existing BWD launchers; '
              'CONV24 ROUTE reports direct_out or torch_return_copy for the default module. '
              'Boundary layers use project operators.')
        print(f'[OPS] repeated validation={args.ops_validate}; '
              f'Torch matmul precision={torch.get_float32_matmul_precision()}')
    elif args.verbose:
        print(f'[OPS] base={args.fusion_ops}; Conv13={args.conv13_backend}')
    if ops.has_conv13 and args.verbose:
        print('[CONV13] separate views/outputs; GPU kernel has no role mask; '
              f'plan={"measured during warmup" if args.conv13_tune else "default serial route"}')
    if args.self_test:
        model = run_self_test(args, ops, reference_ops)
        if args.verbose:
            report_flex_ops(ops, model)
        return
    if args.AccTest:
        args.Iteration, args.num_exp, args.skip_eval = 0, 1, True
    args.outer_loop, args.inner_loop = get_loops(args.ipc)
    if args.AccTest:
        args.outer_loop = 1
    args.dsa, args.dsa_param = args.method == 'DSA', ParamDiffAug()
    args.dc_aug_param = None
    for directory in (args.data_path, args.save_path):
        Path(directory).mkdir(parents=True, exist_ok=True)
    if args.verbose:
        backend = ('hybrid' if ops.has_conv13 or ops.has_norm else 'reference') if reference_ops else args.fusion_ops
        print(f'[RUN] {args.method} | {args.dataset} | {args.model} | IPC={args.ipc} | Fuse={args.Fuse} | backend={backend}')
        print(f'[CONFIG] device={args.device} | use_tc={args.use_tc} | v_fuse={args.v_fuse} | '
              f'lr_img={args.lr_img} | lr_net={args.lr_net} | batch_real={args.batch_real} | batch_train={args.batch_train}')
        print(f'[SCHEDULE] f_first; F={args.Fuse}; contiguous cohorts={args.Fuse // 2}+{args.Fuse // 2}; prime12 -> (13,24) -> drain34')
        print('[UPDATE] one shared syn SGD step per outer loop after all classes and both cohorts drain')
        details = {key: value for key, value in vars(args).items() if key != 'dsa_param'}
        print(f'[CONFIG ALL] {details}')
    dataset_messages = StringIO()
    try:
        with stage_timer(args, None, 'dataset'), redirect_stdout(sys.stdout if args.verbose else dataset_messages):
            channel, im_size, classes, class_names, mean, std, dst_train, dst_test, testloader = get_dataset(args.dataset, args.data_path)
    finally:
        if not args.verbose:
            # Hide only the routine torchvision cache confirmation. Other
            # diagnostics and exceptions retain their original visibility.
            for line in dataset_messages.getvalue().splitlines():
                if line.strip() != 'Files already downloaded and verified':
                    print(line)
    del class_names, dst_test
    model_eval_pool = get_eval_pool(args.eval_mode, args.model, args.model)
    accs_all_exps = {name: [] for name in model_eval_pool}
    evaluation_steps = set(range(0, args.Iteration + 1, 500)) if args.eval_mode in ('S', 'SS') else set()
    evaluation_steps.add(args.Iteration)
    warmup = 0 if args.AccTest else args.warmup_iters
    final_iteration = args.Iteration + warmup
    if args.verbose:
        print(f'[LOOP] measured_iter=0..{args.Iteration} ({args.Iteration + 1} total/experiment) | '
              f'warmup={warmup} | outer={args.outer_loop} | inner={args.inner_loop} | '
              f'eval={"off" if args.skip_eval else "on"}', flush=True)
        train_epochs = max(0, args.outer_loop - 1) * args.Fuse * args.inner_loop
        print(f'[WORK] complete_iterations/experiment={final_iteration + 1} | '
              f'student_epoch_calls/iteration={train_epochs} | '
              f'student_epoch_calls/experiment={(final_iteration + 1) * train_epochs}', flush=True)
    stats = {'total': 0.0, 'kernel': 0.0}
    peak_reserved = peak_allocated = peak_growth = 0
    data_save = []
    for exp in range(args.num_exp):
        # Each experiment can prepare new workloads during its own warmup.
        ops.unfreeze_tuning()
        if args.verbose:
            args._startup_stages = set()
            args._progress_context = f'exp={exp + 1}/{args.num_exp}'
            args._progress_task = ''
            print(f'\n[EXPERIMENT] {exp + 1}/{args.num_exp}', flush=True)
        with stage_timer(args, None, 'prepare_data'):
            samples = [dst_train[i] for i in range(len(dst_train))]
            images_all = torch.stack([sample[0] for sample in samples]).to(args.device)
            indices_class = [[] for _ in range(classes)]
            for index, (_, label) in enumerate(samples):
                indices_class[int(label)].append(index)
            del samples
        if any(not indices for indices in indices_class):
            raise ValueError('Every class must have real images')
        def get_images(class_id, count):
            indices = np.random.permutation(indices_class[class_id])[:count]
            return images_all[indices]
        image_syn = torch.randn(classes * args.ipc, channel, *im_size,
                                device=args.device, dtype=torch.float32, requires_grad=True)
        label_syn = torch.arange(classes, device=args.device).repeat_interleave(args.ipc)
        if args.init == 'real':
            with torch.no_grad():
                for c in range(classes):
                    initial = get_images(c, args.ipc)
                    if len(initial) != args.ipc:
                        raise ValueError('Real initialization requires at least ipc images per class')
                    image_syn[c * args.ipc:(c + 1) * args.ipc].copy_(initial)
        optimizer_img = torch.optim.SGD([image_syn], lr=args.lr_img, momentum=0.5)
        image_gradient = torch.zeros_like(image_syn)
        criterion = nn.CrossEntropyLoss().to(args.device)
        with stage_timer(args, None, 'model_workspace'):
            create_network, model, cohorts = _execution_models(args, channel, classes, im_size,
                                                              reference=reference_ops)
            workspace = model.allocate_fused_workspace(args.ipc) if args.preallocate else None
            inputs = ClassInputBuffers(args.Fuse // 2, args.ipc, args.batch_real, image_syn)
        if args.verbose and workspace is None:
            print('[WORKSPACE] allocated inside CORE once per outer loop', flush=True)
        elif args.verbose:
            owned_bytes = sum(t.numel() * t.element_size() for t in workspace._owned)
            print(f'[WORKSPACE] allocated once per experiment: {owned_bytes / 1024**2:.2f} MiB')
        for it in range(final_iteration + 1):
            measured = it >= warmup
            measured_it = it - warmup
            if args.verbose:
                progress_iteration = (f'iter={measured_it}/{args.Iteration}' if measured
                                      else f'warmup={it + 1}/{warmup}')
                args._progress_context = f'exp={exp + 1}/{args.num_exp} {progress_iteration}'
                args._progress_task = ''
                print(f'[PROGRESS] {args._progress_context} start (complete training iteration)', flush=True)
            if (measured and not args.skip_eval and measured_it in evaluation_steps
                    and it != final_iteration):
                _evaluate_and_save_preview(image_syn, label_syn, testloader, args,
                    model_eval_pool, accs_all_exps, exp, measured_it, it == final_iteration,
                    channel, classes, im_size, mean, std)
            if it == warmup and warmup and (ops.has_conv13 or ops.has_norm):
                ops.freeze_tuning()
                if args.verbose:
                    print('[OPS] warmup complete; plans/templates frozen for measured iterations', flush=True)
            _synchronize_device(args)
            started_total = time.perf_counter()
            networks = [create_network(1) for _ in range(args.Fuse)]
            train_nets = [FusedLogitsWrapper(net) for net in networks]
            net_optimizers = [torch.optim.SGD(net.parameters(), lr=args.lr_net) for net in networks]
            lanes = args.Fuse // 2
            cohort_networks = [networks[:lanes], networks[lanes:]]
            base_shapes = canonical_parameter_shapes(networks[0])
            loss_total = torch.zeros((), device=args.device)
            args.dc_aug_param = None
            for outer in range(args.outer_loop):
                if args.verbose:
                    args._progress_context = (f'exp={exp + 1}/{args.num_exp} {progress_iteration} '
                                              f'outer={outer + 1}/{args.outer_loop}')
                    args._progress_task = ''
                    print(f'[PROGRESS] {args._progress_context} core start', flush=True)
                if workspace is not None and workspace.phase != 'empty':
                    raise RuntimeError('Cannot refresh weights while prior tapes are live')
                load_cohort_weights(model, networks)
                for cohort, members in zip(cohorts, cohort_networks):
                    load_cohort_weights(cohort, members)
                del cohort, members
                image_gradient.zero_()
                image_syn.grad = image_gradient
                if args.verbose:
                    _synchronize_device(args)
                    started_progress_core = time.perf_counter()
                if measured:
                    _synchronize_device(args)
                    if torch.device(args.device).type == 'cuda':
                        entry_allocated = torch.cuda.memory_allocated(args.device)
                        torch.cuda.reset_peak_memory_stats(args.device)
                    started_kernel = time.perf_counter()
                loss_outer = interleaved_class_gradients(model, workspace, cohorts,
                    cohort_networks, image_syn, label_syn, get_images, base_shapes,
                    classes, args, stats if measured else None, ops=ops, inputs=inputs)
                if measured:
                    _synchronize_device(args)
                    stats['kernel'] += time.perf_counter() - started_kernel
                    if torch.device(args.device).type == 'cuda':
                        call_peak = torch.cuda.max_memory_allocated(args.device)
                        peak_allocated = max(peak_allocated, call_peak)
                        peak_growth = max(peak_growth, max(0, call_peak - entry_allocated))
                        peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved(args.device))
                if args.verbose:
                    if not measured:
                        _synchronize_device(args)
                    print(f'[PROGRESS] {args._progress_context} core done | '
                          f'elapsed={time.perf_counter() - started_progress_core:.6f}s', flush=True)
                optimizer_img.step()
                if outer != args.outer_loop - 1:
                    if args.verbose:
                        args._progress_task = ''
                        print(f'[PROGRESS] {args._progress_context} student_train start | '
                              f'networks={args.Fuse} epochs/network={args.inner_loop} (outside CORE)', flush=True)
                        _synchronize_device(args)
                        started_student = time.perf_counter()
                    with stage_timer(args, None, 'student_train'):
                        for net, optimizer in zip(train_nets, net_optimizers):
                            network_train_once(net, optimizer, criterion, image_syn, label_syn, args)
                        del net, optimizer
                    if args.verbose:
                        _synchronize_device(args)
                        print(f'[PROGRESS] {args._progress_context} student_train done | '
                              f'elapsed={time.perf_counter() - started_student:.6f}s', flush=True)
                loss_total.add_(loss_outer)
            # These are the independently initialized networks for this grouped iteration.
            del networks, train_nets, net_optimizers, cohort_networks
            loss_avg = loss_total.item() / (classes * args.outer_loop)
            _synchronize_device(args)
            if measured:
                stats['total'
                ''] += time.perf_counter() - started_total
            if args.verbose:
                if not measured:
                    print(f'[WARMUP] {it + 1}/{warmup}', flush=True)
                elif measured_it % 10 == 0 or it == final_iteration:
                    print(f'{get_time()} [ITER] {measured_it:04d}/{args.Iteration:04d} loss={loss_avg:.6f}', flush=True)
            if it == final_iteration:
                if not args.skip_eval:
                    _evaluate_and_save_preview(image_syn, label_syn, testloader, args,
                        model_eval_pool, accs_all_exps, exp, measured_it, True,
                        channel, classes, im_size, mean, std)
                data_save.append([image_syn.detach().cpu().clone(), label_syn.detach().cpu().clone()])
                filename = f'res_fused13_24_F{args.Fuse}_{args.method}_{args.dataset}_{args.model}_{args.ipc}ipc.pt'
                if not args.preallocate:
                    filename = filename[:-3] + '_no_prealloc.pt'
                torch.save({'preallocate': args.preallocate, 'data': data_save,
                            'accs_all_exps': accs_all_exps,
                            'schedule': 'fixed_snapshot_outer', 'layout': 'f_f',
                            'fusion_ops': args.fusion_ops, 'conv13_backend': args.conv13_backend,
                            'conv13_plans': ops.conv13_plan_info(),
                            'norm13_backend': args.norm13_backend,
                            'norm_cache': ops.norm_cache_info()},
                           str(Path(args.save_path) / filename))
    memory = f'{peak_allocated / 1024**2:.2f} MiB' if torch.device(args.device).type == 'cuda' else 'n/a (CPU)'
    runtime_label = 'diagnostic_runtime' if args.AccTest else ('cold_runtime' if warmup == 0 else 'runtime')
    print(f"[CORE] {runtime_label}={stats['kernel']:.6f}s | peak_allocated={memory} | preallocate={int(args.preallocate)}", flush=True)
    if args.verbose:
        print(f'[FINISHED] experiments={args.num_exp} | measured_iterations/experiment={args.Iteration + 1} | '
              f'network_jobs/experiment={(args.Iteration + 1) * args.Fuse}')
        print(f"[TIMING] total={stats['total']:.6f}s (all experiments; warmup/evaluation/checkpoint excluded)")
        print('[TIMING] core is synchronized class-work wall time: real + syn + matching + aggregation; '
              'excludes model setup, weight refresh, image SGD and student training; summed without Fuse amortization')
        if args.split_fwd_barrier:
            for key in ('prepare_real', 'prime12', 'stage13', 'stage24', 'matching', 'accumulate', 'drain34'):
                print(f'[TIMING] {key}={stats.get(key, 0.0):.6f}s')
        if torch.device(args.device).type == 'cuda':
            print(f'[MEMORY] core peak growth={peak_growth / 1024**2:.2f} MiB; '
                  f'allocator reserved={peak_reserved / 1024**2:.2f} MiB')
        report_flex_ops(ops, model)
    if args.AccTest:
        print('[TIMING] AccTest includes correctness checks and has no performance warmup; diagnostic time only')
    if args.skip_eval and args.verbose:
        print('[EVAL] skipped; enable with --no-skip-eval')
    elif not args.skip_eval:
        for name, accs in accs_all_exps.items():
            print(f'[RESULT] {name}: n={len(accs)}, mean={100*np.mean(accs):.2f}%, std={100*np.std(accs):.2f}%')


if __name__ == '__main__':
    main()
