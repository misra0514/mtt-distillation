#!/usr/bin/env python3
"""Profile the supplied Original MTT / Conv FlexFuse scripts without editing them.

Examples (from the MTT project directory):
    python profile_distill.py --check -- distill_original_timeTest.py --syn_steps 1
    python profile_distill.py --output profiles/original -- distill_original_timeTest.py --ipc 1 --syn_steps 1
    python profile_distill.py --output profiles/flex10 -- distill_flexFuse_timeTest_conv_datalayout.py --ipc 1 --syn_steps 1 --K 1 --family 1-0 --v_fuse --datalayout f_f

Only Python standard-library modules are imported in the launcher. The worker
compiles a validated, instrumented AST in memory and runs it as __main__ with
its original filename and command-line arguments. No source file is written.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tokenize
import types

PROF = "__mtt_nsys_window__"


class LayoutError(ValueError):
    pass


def one(nodes, predicate, description):
    hits = [node for node in nodes if predicate(node)]
    if len(hits) != 1:
        raise LayoutError(f"Expected exactly one {description}, found {len(hits)}. "
                          "Target layout differs from the supported source versions.")
    return hits[0]


def expr_key(node):
    return ast.dump(node, include_attributes=False)


def exact(code):
    key = expr_key(ast.parse(code).body[0])
    return lambda node: expr_key(node) == key


def assign(name, call=None):
    def match(node):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            return False
        target = node.targets[0]
        if isinstance(target, (ast.Tuple, ast.List)):
            targets = target.elts
        else:
            targets = [target]
        if not any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return False
        return call is None or (isinstance(node.value, ast.Call)
                                and ast.unparse(node.value.func) == call)
    return match


def for_loop(var, expression):
    key = expr_key(ast.parse(expression, mode="eval").body)
    return lambda node: (isinstance(node, ast.For) and isinstance(node.target, ast.Name)
                         and node.target.id == var and expr_key(node.iter) == key)


def no_grad(node):
    return (isinstance(node, ast.With) and len(node.items) == 1
            and ast.unparse(node.items[0].context_expr) == "torch.no_grad()")


def read_source(path):
    with tokenize.open(path) as file:
        return file.read()


def instrument(path, requested_kind="auto"):
    """Validate the expected layout and insert only profiling control calls."""
    tree = ast.parse(read_source(path), filename=str(path))
    if any(isinstance(n, ast.Name) and n.id == PROF for n in ast.walk(tree)):
        raise LayoutError("Target already uses the reserved profiling variable")
    main = one(tree.body, lambda n: isinstance(n, ast.FunctionDef) and n.name == "main",
               "main() function")
    loop = one(main.body, for_loop("it", "range(0, args.Iteration+1)"), "outer iteration loop")
    step = one(loop.body, for_loop("step", "range(args.syn_steps)"), "synthetic-step loop")
    increment = one(main.body, exact("args.Iteration += warmup"), "warmup iteration adjustment")
    prep = one(loop.body, exact("student_net.train()"), "expert preparation start")
    compute = one(loop.body, exact("syn_images = image_syn"), "compute start")
    opt = one(loop.body, exact("optimizer_img.step()"), "image optimizer")
    opt_end = one(loop.body, exact("optimizer_lr.step()"), "LR optimizer")
    if not loop.body.index(prep) < loop.body.index(compute) < loop.body.index(step) < loop.body.index(opt) < loop.body.index(opt_end):
        raise LayoutError("Unexpected order of outer-loop anchors")
    if main.body.index(increment) >= main.body.index(loop):
        raise LayoutError("Warmup iteration adjustment must precede the loop")

    is_original = any(assign("out", "student_net")(n) for n in step.body)
    is_flex = any(no_grad(n) and any(assign("x_conv1", "student_net")(s) for s in n.body)
                  for n in step.body)
    if is_original == is_flex:
        raise LayoutError("Unable to uniquely identify Original or Conv FlexFuse layout")
    kind = "original" if is_original else "flex"
    if requested_kind != "auto" and kind != requested_kind:
        raise LayoutError(f"Requested {requested_kind}, but source matches {kind}")
    plan = []

    def insert(block, anchor, code, label, after=False):
        index = block.index(anchor) + int(after)
        nodes = ast.parse(code).body
        for n in nodes:
            ast.copy_location(n, anchor)
        block[index:index] = nodes
        plan.append(dict(label=label, line=anchor.lineno, position="after" if after else "before"))

    def mark(block, predicate, label):
        anchor = one(block, predicate, label + " start")
        insert(block, anchor, f"{PROF}.stage({label!r})", label)
        return anchor

    # Override only the number of iterations/warmup, not the workload arguments.
    first = main.body[0]
    if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)):
        insert(main.body, first, f"{PROF}.configure(args)", "CONFIGURE", after=True)
    else:
        insert(main.body, first, f"{PROF}.configure(args)", "CONFIGURE")
    insert(main.body, increment, f"warmup = {PROF}.warmup", "WARMUP_LIMIT")
    insert(loop.body, prep, f"{PROF}.before_prep(it, warmup)", "EXPERT_PREP")
    insert(loop.body, compute, f"{PROF}.before_compute(it, warmup)", "INPUT_PREP")
    if kind == "original":
        mark(step.body, assign("x"), "INPUT")
        fwd = mark(step.body, assign("out", "student_net"), "FWD")
        bwd = mark(step.body, lambda n: isinstance(n, ast.Assign) and assign("grad")(n)
                   and isinstance(n.value, ast.Subscript) and isinstance(n.value.value, ast.Call)
                   and ast.unparse(n.value.value.func) == "torch.autograd.grad"
                   and any(k.arg == "create_graph" and isinstance(k.value, ast.Constant)
                           and k.value.value is True for k in n.value.value.keywords),
                   "BWD_CREATE_GRAPH")
        update = mark(step.body, lambda n: isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                      and ast.unparse(n.value.func) == "student_params.append", "INNER_UPDATE")
        loss = mark(loop.body, assign("param_loss"), "TRAJECTORY_LOSS")
        zero = mark(loop.body, exact("optimizer_img.zero_grad()"), "ZERO_GRAD")
        outer = mark(loop.body, exact("grand_loss.backward()"), "OUTER_BACKWARD")
        if not fwd.lineno < bwd.lineno < update.lineno < loss.lineno < zero.lineno < outer.lineno < opt.lineno:
            raise LayoutError("Unexpected Original stage order")
    else:
        mark(step.body, lambda n: assign("x")(n) and isinstance(n.value, ast.Subscript), "INPUT")
        inner = one(step.body, lambda n: no_grad(n) and any(assign("x_conv1", "student_net")(s) for s in n.body),
                    "manual inner no_grad block")
        fwd = mark(inner.body, assign("x_conv1", "student_net"), "FWD")
        bwd = mark(inner.body, assign("dx_out", "crossEntropy_bwd"), "BWD_MANUAL")
        update = mark(step.body, assign("grad", "torch.cat"), "INNER_UPDATE")
        compact = one(loop.body, lambda n: no_grad(n) and any(isinstance(s, ast.If) and ast.unparse(s.test) == "Fuse != bwd_Fuse" for s in n.body),
                      "active-lane weight selection block")
        insert(loop.body, compact, f"{PROF}.stage('WEIGHT_SELECT')", "WEIGHT_SELECT")
        outer = one(loop.body, lambda n: no_grad(n) and any(assign("ddx_norm", "conv_double_bwd")(s) for s in n.body),
                    "manual outer no_grad block")
        loss = mark(outer.body, assign("param_loss"), "TRAJECTORY_LOSS")
        ddprep = mark(outer.body, exact("optimizer_img.zero_grad()"), "DBWD_PREP")
        dbwd = mark(outer.body, assign("ddx_norm", "conv_double_bwd"), "DBWD")
        bwd21 = mark(outer.body, assign("dx_lin_d1", "grouped_linear_bwd"), "BWD2-1")
        if not fwd.lineno < bwd.lineno < update.lineno < compact.lineno < loss.lineno < ddprep.lineno < dbwd.lineno < bwd21.lineno < opt.lineno:
            raise LayoutError("Unexpected FlexFuse stage order")
    # Original and Flex have different optimizer behavior; we leave it untouched.
    insert(loop.body, opt, f"{PROF}.stage('OPTIMIZER')", "OPTIMIZER")
    insert(loop.body, opt_end, f"{PROF}.end_iteration()", "END_ITERATION", after=True)
    ast.fix_missing_locations(tree)
    compiled = compile(tree, str(path), "exec")
    return compiled, kind, sorted(plan, key=lambda row: (row["line"], row["position"] == "after")), tree


class ProfileWindow:
    def __init__(self, torch, warmup, iterations, scope, detail):
        self.torch = torch
        self.cuda = torch.cuda
        self.warmup = warmup
        self.iterations = iterations
        self.scope = scope
        self.detail = detail
        self.active = False
        self.completed = False
        self.current = None
        self.count = 0
        self.stage_name = None
        self.detail_ctx = None

    def configure(self, args):
        if args.AccTest:
            raise ValueError("Do not enable --AccTest for profiling (changes the workload)")
        if args.use_barrier:
            raise ValueError("Remove --use-barrier: internal synchronizations distort the timeline")
        if args.syn_steps != 1:
            raise ValueError("Use --syn_steps 1 for the four-stage MTT comparison")
        # Both supplied scripts use an inclusive loop and add warmup later.
        args.Iteration = self.iterations - 1

    def _open(self, it, warmup):
        if not self.active:
            if it != warmup:
                raise RuntimeError("Missed the first requested iteration")
            self.cuda.synchronize()
            if self.detail:
                self.detail_ctx = self.torch.autograd.profiler.emit_nvtx(record_shapes=False)
                self.detail_ctx.__enter__()
            print(f"[MTT PROFILE] START warmup={warmup} iterations={self.iterations} scope={self.scope}", flush=True)
            self.cuda.profiler.start()
            self.active = True
        if self.current is not None:
            raise RuntimeError("Previous iteration remains open")
        self.current = it - warmup
        self.cuda.nvtx.range_push(f"MTT/ITER/{self.current}")

    def before_prep(self, it, warmup):
        if it < warmup or self.completed:
            return
        if self.active or self.scope == "iteration":
            self._open(it, warmup)
            self.stage("EXPERT_PREP")

    def before_compute(self, it, warmup):
        if it < warmup or self.completed:
            return
        if self.current is None:
            self._open(it, warmup)
        self.stage("INPUT_PREP")

    def stage(self, name):
        if not self.active:
            return
        if self.current is None:
            raise RuntimeError("Stage outside an open iteration")
        if self.stage_name is not None:
            self.cuda.nvtx.range_pop()
        self.cuda.nvtx.range_push("MTT/" + name)
        self.stage_name = name

    def end_iteration(self):
        if not self.active:
            return
        if self.current is None:
            raise RuntimeError("No iteration to close")
        if self.stage_name is not None:
            self.cuda.nvtx.range_pop()
            self.stage_name = None
        self.cuda.nvtx.range_pop()
        self.current = None
        self.count += 1
        if self.count == self.iterations:
            # No synchronization between stages or measured iterations.
            self.cuda.synchronize()
            self.cuda.profiler.stop()
            self.active = False
            if self.detail_ctx is not None:
                self.detail_ctx.__exit__(None, None, None)
                self.detail_ctx = None
            self.completed = True
            print(f"[MTT PROFILE] STOP captured={self.count}", flush=True)

    def assert_complete(self):
        if not self.completed or self.count != self.iterations:
            raise RuntimeError(f"Incomplete capture: {self.count}/{self.iterations}")

    def abort(self):
        # Best-effort cleanup only on exceptions, never claim success.
        if self.active:
            if self.stage_name is not None:
                self.cuda.nvtx.range_pop()
                self.stage_name = None
            if self.current is not None:
                self.cuda.nvtx.range_pop()
                self.current = None
            self.cuda.synchronize()
            self.cuda.profiler.stop()
            self.active = False
        if self.detail_ctx is not None:
            self.detail_ctx.__exit__(None, None, None)
            self.detail_ctx = None


def worker(argv):
    p = argparse.ArgumentParser(description="Internal instrumented worker")
    p.add_argument("--warmup", type=int, required=True)
    p.add_argument("--iters", type=int, required=True)
    p.add_argument("--scope", choices=("compute", "iteration"), required=True)
    p.add_argument("--kind", choices=("original", "flex"), required=True)
    p.add_argument("--source-sha256", required=True)
    p.add_argument("--autograd-nvtx", action="store_true")
    p.add_argument("target", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    target = a.target[1:] if a.target and a.target[0] == "--" else a.target
    path = Path(target[0]).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != a.source_sha256:
        raise RuntimeError("Target source changed between launcher validation and worker start")
    code, kind, _, _ = instrument(path, a.kind)
    # Set normal script import/argv semantics before executing the target.
    sys.argv = [str(path), *target[1:]]
    sys.path[0] = str(path.parent)
    import torch
    from torch.cuda import profiler  # ensure the CUDA profiler submodule is loaded
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in the selected Python environment")
    profile = ProfileWindow(torch, a.warmup, a.iters, a.scope, a.autograd_nvtx)
    module = types.ModuleType("__main__")
    module.__file__ = str(path)
    module.__package__ = None
    module.__spec__ = None
    module.__dict__[PROF] = profile
    old_main = sys.modules.get("__main__")
    sys.modules["__main__"] = module
    try:
        exec(code, module.__dict__)
        profile.assert_complete()
    finally:
        if not profile.completed:
            try:
                profile.abort()
            except Exception as e:
                print(f"[MTT PROFILE] cleanup warning: {e}", file=sys.stderr)
        sys.modules["__main__"] = old_main
    return 0


def verify_sqlite(path):
    """Report whether the known hardware-sample table has any rows."""
    try:
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "GPU_METRICS" in tables:
                found = db.execute("SELECT 1 FROM GPU_METRICS LIMIT 1").fetchone() is not None
                if not found:
                    print("[WARNING] GPU_METRICS is empty; verify GPU counter permissions/metric set.", file=sys.stderr)
                    return False
                print("[MTT PROFILE] GPU_METRICS contains samples.", flush=True)
                return True
            print("[WARNING] No GPU_METRICS table in this export. Check the GPU Metrics row in the report; older schemas may differ.", file=sys.stderr)
            return None
    except sqlite3.Error as e:
        print(f"[WARNING] Could not validate SQLite: {e}", file=sys.stderr)
        return None


def launch(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", help="Output basename, e.g. profiles/original_ipc1")
    p.add_argument("--kind", choices=("auto", "original", "flex"), default="auto")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=1, help="Captured outer iterations, not target --Iteration")
    p.add_argument("--scope", choices=("compute", "iteration"), default="compute",
                   help="compute excludes first expert prep; iteration includes it")
    p.add_argument("--gpu", default="0", help="Physical Nsight GPU ID")
    p.add_argument("--frequency", type=int, default=50000)
    p.add_argument("--metrics-set", default=None)
    p.add_argument("--autograd-nvtx", action="store_true")
    p.add_argument("--nsys", default="nsys")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--check", action="store_true", help="Validate source anchors and compile in memory; no CUDA or nsys needed")
    p.add_argument("--dry-run", action="store_true", help="Print the Nsight command without launching it")
    p.add_argument("target", nargs=argparse.REMAINDER, help="-- original_distill.py [original arguments]")
    a = p.parse_args(argv)
    target = a.target[1:] if a.target and a.target[0] == "--" else a.target
    if not target or not Path(target[0]).is_file():
        p.error("Provide an existing distill script after --")
    if a.warmup < 0 or a.iters < 1 or not 10 <= a.frequency <= 200000:
        p.error("Require warmup >= 0, iters >= 1, and frequency between 10 and 200000 Hz")
    path = Path(target[0]).resolve()
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        _, kind, plan, _ = instrument(path, a.kind)
    except (LayoutError, SyntaxError) as e:
        p.error(str(e))
    print(f"[MTT PROFILE] {kind}: {path}", flush=True)
    for row in plan:
        print(f"  {row['label']:22s} {row['position']:6s} line {row['line']}")
    if a.check:
        print("[MTT PROFILE] Source validated; no file changed.", flush=True)
        return 0
    if not a.output:
        p.error("--output is required unless using --check")
    if a.scope == "compute" and a.iters > 1:
        print("[MTT PROFILE] Subsequent captured iterations include EXPERT_PREP. Only the first is excluded.", flush=True)
    nsys = shutil.which(a.nsys)
    if not nsys:
        p.error("nsys not found; install Nsight Systems or set --nsys /path/to/nsys")
    help_result = subprocess.run([nsys, "profile", "--help"], capture_output=True, text=True, errors="replace")
    help_text = help_result.stdout + help_result.stderr
    if "--gpu-metrics-devices" in help_text:
        device_opt = "--gpu-metrics-devices"
    elif "--gpu-metrics-device" in help_text:
        device_opt = "--gpu-metrics-device"
    else:
        p.error("This nsys version does not expose GPU metric sampling")
    if "--capture-range-end" not in help_text:
        p.error("This nsys version does not support --capture-range-end; upgrade Nsight Systems")
    output = Path(a.output).resolve()
    if output.suffix in (".nsys-rep", ".qdrep", ".sqlite"):
        p.error("Specify an output basename without report extension")
    output.parent.mkdir(parents=True, exist_ok=True)
    reports = [Path(str(output) + s) for s in (".nsys-rep", ".qdrep")]
    sqlite = Path(str(output) + ".sqlite")
    metadata = Path(str(output) + ".profile.json")
    if not a.overwrite and any(f.exists() for f in [*reports, sqlite, metadata]):
        p.error("Output exists; choose a new name or use --overwrite")
    cmd = [nsys, "profile", "--trace=cuda,nvtx", "--sample=none",
           "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
           f"{device_opt}={a.gpu}", f"--gpu-metrics-frequency={a.frequency}",
           f"--output={output}", f"--force-overwrite={'true' if a.overwrite else 'false'}"]
    if "--cpuctxsw" in help_text:
        cmd.append("--cpuctxsw=none")
    if a.metrics_set:
        cmd.append(f"--gpu-metrics-set={a.metrics_set}")
    if "--export" in help_text:
        cmd.append("--export=sqlite")
    cmd += [a.python, str(Path(__file__).resolve()), "--_worker",
            "--warmup", str(a.warmup), "--iters", str(a.iters), "--scope", a.scope,
            "--kind", kind, "--source-sha256", source_hash]
    if a.autograd_nvtx:
        cmd.append("--autograd-nvtx")
    cmd += ["--", str(path), *target[1:]]
    print("[MTT PROFILE]", subprocess.list2cmdline(cmd) if os.name == "nt" else shlex.join(cmd), flush=True)
    if a.dry_run:
        return 0
    if a.overwrite:
        # Prevent a failed run from being mistaken for a stale successful report.
        for old in [*reports, sqlite, metadata]:
            if old.is_file():
                old.unlink()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    started = stopped = False
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            started |= "[MTT PROFILE] START " in line
            stopped |= "[MTT PROFILE] STOP " in line
        rc = proc.wait()
    if rc or not (started and stopped):
        print(f"[MTT PROFILE] FAILED: return={rc}, start={started}, stop={stopped}", file=sys.stderr)
        return rc if rc > 0 else 1
    report = next((f for f in reports if f.is_file()), None)
    if report is None:
        print("[MTT PROFILE] FAILED: no report file generated", file=sys.stderr)
        return 1
    if not sqlite.is_file():
        rc = subprocess.run([nsys, "export", "--type=sqlite", str(report)], check=False).returncode
        if rc or not sqlite.is_file():
            print("[WARNING] SQLite export failed. The original report is still available.", file=sys.stderr)
    samples = verify_sqlite(sqlite) if sqlite.is_file() else None
    if hashlib.sha256(path.read_bytes()).hexdigest() != source_hash:
        raise RuntimeError("Target file changed during run (not written by the launcher)")
    metadata.write_text(json.dumps(dict(source=str(path), source_sha256=source_hash, kind=kind,
        target_args=target[1:], warmup=a.warmup, captured_iterations=a.iters, scope=a.scope,
        frequency_hz=a.frequency, physical_gpu=a.gpu, metric_set=a.metrics_set,
        autograd_nvtx=a.autograd_nvtx, gpu_metrics_table_has_samples=samples,
        stage_anchors=plan, command=cmd), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[MTT PROFILE] Report: {report}\n[MTT PROFILE] Metadata: {metadata}", flush=True)
    if sqlite.is_file():
        print(f"[MTT PROFILE] SQLite: {sqlite}", flush=True)
    if samples is False:
        return 2
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--_worker":
        sys.exit(worker(sys.argv[2:]))
    sys.exit(launch(sys.argv[1:]))
