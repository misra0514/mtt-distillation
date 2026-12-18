#!/usr/bin/env bash
# DC kernel benchmark. Place beside the three main files, or in the parent of DC/.
# bash rundistill_dc.sh --ipc 1 --dry-run
# bash rundistill_dc.sh --ipc 1 --K 4,8,16 --name conv_a
# bash rundistill_dc.sh --cases hfuse --layout bf --TensorCore off --skip-max
# bash rundistill_dc.sh --vmax-only --ipc 10 --hfuse-k 4,8 --optimal-k 4,6
# summary.csv keeps both runs. Use selected_s for the measured seconds and
# estimated_full_kernel_s for the scaled total. matrix.csv uses the latter.
# For a list of K values, VMAX minimizes full seconds / K over valid candidates.
# Peak memory is never scaled. The current OptimalFuse reports only the core
# window, while Original and Hfuse report the full measured iteration window.
# GPU_MONITOR_INTERVAL=0 disables GPU sampling. LOG_DIR sets the campaign folder.
# One file. Python 3.9+ standard library controls the sweep and writes the CSVs.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python}" -u - "$script_dir" "$@" <<'PYTHON'
import argparse
import ast
import csv
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from itertools import product
from pathlib import Path

HERE = Path(sys.argv.pop(1))
ENV = os.environ.get
FILES = {"original": "main_original.py", "hfuse": "main_Hfuse.py",
         "optimalfuse": "main_optimalFuse.py"}
MODELS = {"conv": "ConvNet", "vit": "ViT", "resnet": "ResNet18", "vgg": "VGG11"}
DATASETS = {"cifar10": "CIFAR10", "tiny": "Tiny", "imagenet": "ImageNet"}
IPCS = {"CIFAR10": [1, 10, 50, 100], "Tiny": [1, 5, 10], "ImageNet": [1, 5, 10]}
# These are starting values from the supplied sweep, not measured DC limits.
CONV_K = {1: 60, 10: 32, 50: 8, 100: 4}
OTHER_K = {1: 12, 10: 6, 50: 4, 100: 4}


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def numbers(value):
    return list(dict.fromkeys(positive(x) for x in value.split(",")))


def select(raw, names, aliases=None):
    lookup = {v.lower(): v for v in names.values()}
    lookup.update(names)
    lookup.update(aliases or {})
    result = []
    for key in raw.lower().split(","):
        key = key.strip()
        if key in ("all", "both"):
            result.extend(names.values())
        elif key in lookup:
            result.append(lookup[key])
        else:
            raise ValueError(f"unknown selection {key!r}, choose from {', '.join(names)}")
    return list(dict.fromkeys(result))


def options():
    p = argparse.ArgumentParser(prog="bash rundistill_dc.sh", allow_abbrev=False,
        description="DC. Two independent runs per case. FF uses run 2. Original and BF use both.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add = p.add_argument
    add("--model", "--models", "-m", default=ENV("MODEL_SELECTION", "conv"),
        help="conv,vit,resnet,vgg or all")
    add("--dataset", "--datasets", "-d", default=ENV("DATASET_SELECTION", "cifar10"),
        help="cifar10,tiny,imagenet or all. Requires support in utils_dc and the model")
    add("--ipc", "--ipcs", default=ENV("IPC_SELECTION", "all"),
        help="dataset IPC filter. CIFAR10 1,10,50,100. Tiny/ImageNet 1,5,10")
    add("--batch-real", "--batch_real", type=numbers, default=ENV("BATCH_REAL", "256"),
        help="one or more real examples per class, comma-separated")
    add("--batch-train", "--batch_train", type=positive, default=ENV("BATCH_TRAIN", "256"))
    add("--init", choices=("noise", "real"), default=ENV("INIT", "real"))
    add("--num-exp", "--num_exp", type=positive, default=1, help="DC experiments per process")
    add("--iters", "--iterations", type=positive,
        help="actual measured count. Default 350, or 50 for ResNet/VGG and ViT with IPC >= 50")
    add("--layout", "--layouts", default=ENV("LAYOUT_SELECTION", "both"), help="bf, ff, both")
    add("--TensorCore", "--tensorcore", "--tensor-core", "--tc", dest="tc",
        default=ENV("TENSORCORE_SELECTION", "both"), help="off, on, both")
    add("--vfuse", default=ENV("VFUSE_SELECTION", "both"),
        help="off, on, both for K=2. VMAX always uses --v_fuse")
    add("--bf-tc-off-only", action="store_true", help="omit only BF fusion with TC on")
    cases = p.add_mutually_exclusive_group()
    cases.add_argument("--cases", "--case", default=ENV("CASE_SELECTION", "all"),
        help="original,hfuse,optimalfuse or all. k2/vmax select that test for both methods")
    cases.add_argument("--original-only", dest="cases", action="store_const", const="original")
    cases.add_argument("--flex-only", "--only-fuse", dest="cases", action="store_const",
                       const="hfuse,optimalfuse")
    vmax = p.add_mutually_exclusive_group()
    vmax.add_argument("--skip-max", "--no-vfusemax", action="store_true")
    vmax.add_argument("--vmax-only", "--vfusemax-only", action="store_true")
    vmax.add_argument("--vfusemax", dest="skip_max", action="store_false", help=argparse.SUPPRESS)
    add("--K", "--k", "--vmax-k", dest="ks", type=numbers,
        help="VMAX candidate(s), e.g. 4,8,16. Default is one preset K per workload")
    add("--hfuse-k", "--k-hfuse", type=numbers, help="override VMAX K for Hfuse (>2)")
    add("--optimal-k", "--optimalfuse-k", "--k-optimal", type=numbers,
        help="override VMAX K for OptimalFuse (even, >=4). K is total Fuse")
    add("--max-iter-divisor", "--max-iter-div", type=positive, default=5,
        help="VMAX measures ceil(iters/divisor), scales time by actual counts")
    add("--prefix", default=ENV("DATA_PREFIX", "/scratch/yguo25/files/mtt-distillation"),
        help="dataset directory is PREFIX/dataset")
    add("--data-path", "--data_path", help="override PREFIX/dataset")
    add("--main-dir", default=ENV("MAIN_DIR"), help="directory containing the training entry points")
    add("--id", "--run-id", default=ENV("RUN_ID", ""), help="reuse a numeric campaign id")
    add("--name", "--log-name", default=ENV("LOG_NAME", ""), help="optional file label")
    add("--log-root", default=ENV("LOG_ROOT", "."), help="parent of id... campaign directories")
    add("--log-dir", "--output-dir", default=ENV("LOG_DIR"), help="explicit output directory")
    add("--keep-results", action="store_true", help="retain per-repeat training checkpoints too")
    add("--dry-run", action="store_true", help="show each two-run configuration without creating files")
    a = p.parse_args()
    try:
        a.models = select(a.model, MODELS)
        a.datasets = select(a.dataset, DATASETS, {"cifar": "CIFAR10", "tinyimagenet": "Tiny",
                          "tiny-imagenet": "Tiny", "imagenet1k": "ImageNet", "imagenet-1k": "ImageNet"})
        a.ipcs = None if a.ipc.lower() == "all" else numbers(a.ipc)
        a.layouts = select(a.layout, {"bf": "bf", "ff": "ff"},
                           {"b_f": "bf", "f_f": "ff", "batch-first": "bf", "fuse-first": "ff"})
        switch = {"off": "off", "on": "on"}
        synonyms = {"true": "on", "false": "off", "1": "on", "0": "off"}
        a.tcs = select(a.tc, switch, synonyms)
        a.vfuses = select(a.vfuse, switch, synonyms)
        a.monitor = float(ENV("GPU_MONITOR_INTERVAL", "2"))
        if not math.isfinite(a.monitor) or a.monitor < 0:
            raise ValueError("GPU_MONITOR_INTERVAL must be nonnegative")
        if a.id and not re.fullmatch("[0-9]+", a.id):
            raise ValueError("--id must be a nonnegative integer")
        if a.name and not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*", a.name):
            raise ValueError("invalid --name")
        if a.data_path is None and not any(t == "--prefix" or t.startswith("--prefix=") for t in sys.argv[1:]):
            a.data_path = ENV("DATA_PATH")
        if not (a.data_path or a.prefix):
            raise ValueError("empty data path")
        a.data = (Path(a.data_path) if a.data_path else Path(a.prefix) / "dataset").expanduser().resolve()
        a.cases = parse_cases(a)
        for alg, override in (("hfuse", a.hfuse_k), ("optimalfuse", a.optimal_k)):
            if (alg, "vmax") not in a.cases:
                continue
            for k in override or a.ks or []:
                if k <= 2 or (alg == "optimalfuse" and k % 2):
                    raise ValueError(f"invalid {alg} VMAX K={k}. K must be >2 and even for OptimalFuse")
    except (ValueError, argparse.ArgumentTypeError) as e:
        p.error(str(e))
    return a


def parse_cases(a):
    choices = set()
    for name in a.cases.lower().split(","):
        name = name.strip().replace("-", "").replace("_", "")
        if name in ("original", "all"):
            choices.add(("original", "baseline"))
        if name == "original":
            continue
        if name in ("all", "flex", "k2", "vfusemax", "vmax"):
            methods = ["hfuse", "optimalfuse"]
        elif name in ("hfuse", "optimal", "optimalfuse"):
            methods = ["hfuse" if name == "hfuse" else "optimalfuse"]
        else:
            raise ValueError(f"unknown --cases value {name!r}")
        for method in methods:
            if name not in ("vfusemax", "vmax") and not a.vmax_only:
                choices.add((method, "k2"))
            if name != "k2" and not a.skip_max:
                choices.add((method, "vmax"))
    if a.vmax_only:
        choices.discard(("original", "baseline"))
    if not choices:
        raise ValueError("no test selected")
    return choices


def entry_point(a, alg):
    """Read declared options without importing torch or launching the workload."""
    base = FILES[alg]
    roots = [Path(a.main_dir).expanduser()] if a.main_dir else [HERE, HERE / "DC", Path.cwd(), Path.cwd() / "DC"]
    override = ENV(alg.upper() + "_FILE")
    if override:
        paths = [Path(override).expanduser()]
    else:
        paths = [d / f for d in roots for f in (base, base.replace(".py", "(1).py"))]
    paths = list(dict.fromkeys(x.resolve() for x in paths))
    existing = [x for x in paths if x.is_file()]
    if not existing and not a.dry_run:
        raise ValueError(f"missing {base}. Set --main-dir /path/to/DC")
    flags = {}
    path = paths[0]
    for path in existing:
        flags = {}
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call) or getattr(call.func, "attr", "") != "add_argument":
                continue
            choices = next((kw.value for kw in call.keywords if kw.arg == "choices"), None)
            values = [x.value for x in getattr(choices, "elts", []) if isinstance(x, ast.Constant)]
            for arg in call.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    flags[arg.value] = values
        if not flags or "--use-tc" in flags:
            break
    if flags and "--use-tc" not in flags:
        raise ValueError(f"{path} lacks --use-tc. Use the TC-enabled version")
    # The supplied OptimalFuse fixes layout='f_f' and only accepts ConvNet.
    # Honor an updated main if it explicitly exposes a layout option.
    models = flags.get("--model") or (["ConvNet"] if alg == "optimalfuse" and "--model" not in flags
                                     else list(MODELS.values()))
    layout_flag = next((x for x in ("--datalayout", "--layout") if x in flags), None)
    if alg == "hfuse" and not flags:
        layout_flag = "--datalayout"
    layouts = {}
    if layout_flag:
        allowed = flags.get(layout_flag) or ["b_f", "f_f"]
        for value in allowed:
            layouts[value.replace("_", "")] = [layout_flag, value]
    elif alg == "optimalfuse":
        layouts["ff"] = []
    return path, models, layouts


@dataclass(frozen=True)
class Case:
    dataset: str
    model: str
    ipc: int
    real: int
    tc: str
    algorithm: str
    layout: str
    kind: str
    vfuse: str
    k: int
    full: int
    count: int
    skip: str = ""

    @property
    def tag(self):
        base = f"{self.dataset} {self.model} ipc={self.ipc} batch_real={self.real} TC={self.tc} {self.algorithm}"
        if self.kind == "baseline":
            return base
        return f"{base} {self.layout} {self.kind} K={self.k} vfuse={self.vfuse}"

    @property
    def group(self):
        return self.dataset, self.model, self.ipc, self.real, self.tc

    @property
    def rule(self):
        return "run2" if self.layout == "ff" else "mean"


def preset_k(dataset, model, ipc):
    if dataset == "CIFAR10":
        return (CONV_K if model == "ConvNet" else OTHER_K)[ipc]
    return 8 if dataset == "Tiny" and ipc == 1 else 4


def plan(a, entries):
    for dataset, model in product(a.datasets, a.models):
        ipcs = [ipc for ipc in IPCS[dataset] if not a.ipcs or ipc in a.ipcs]
        if not ipcs:
            print(f"[SKIP] {dataset} has no matching IPC")
        for ipc, real in product(ipcs, a.batch_real):
            short = model in ("ResNet18", "VGG11") or (model == "ViT" and ipc >= 50)
            full = a.iters or (50 if short else 350)
            n = (full + a.max_iter_divisor - 1) // a.max_iter_divisor
            if ("original", "baseline") in a.cases:
                for tc in a.tcs:
                    yield Case(dataset, model, ipc, real, tc, "original", "base", "baseline",
                               "", 0, full, full)
            for alg, override in (("hfuse", a.hfuse_k), ("optimalfuse", a.optimal_k)):
                if alg not in entries:
                    continue
                path, models, layouts = entries[alg]
                ks = override or a.ks or [preset_k(dataset, model, ipc)]
                for layout, tc in product(a.layouts, a.tcs):
                    if layout == "bf" and tc == "on" and a.bf_tc_off_only:
                        continue
                    skip = ""
                    if model not in models:
                        skip = f"{path.name} does not accept {model}"
                    elif layout not in layouts:
                        skip = f"{path.name} does not support {layout.upper()}"
                    base = (dataset, model, ipc, real, tc, alg, layout)
                    if (alg, "k2") in a.cases:
                        for vf in a.vfuses:
                            yield Case(*base, "k2", vf, 2, full, full, skip)
                    if (alg, "vmax") in a.cases:
                        for k in ks:
                            yield Case(*base, "vmax", "on", k, full, n, skip)


def command(a, c, entry, save_path):
    path, _, layouts = entry
    # These three DC mains loop from 0 through --Iteration, inclusive.
    cmd = [sys.executable, str(path), "--method", "DC", "--dataset", c.dataset,
           "--model", c.model, "--ipc", str(c.ipc), "--batch_real", str(c.real),
           "--batch_train", str(a.batch_train), "--init", a.init, "--num_exp", str(a.num_exp),
           "--Iteration", str(c.count - 1), "--data_path", str(a.data), "--save_path", str(save_path),
           "--skip_eval", "--use-barrier", "--use-tc" if c.tc == "on" else "--no-use-tc"]
    if c.kind != "baseline":
        cmd.extend(["--Fuse", str(c.k), "--v_fuse" if c.vfuse == "on" else "--no-v_fuse"])
        cmd.extend(layouts[c.layout])
    if c.algorithm == "optimalfuse":
        cmd.extend(["--fusion-ops", "triton", "--device", "cuda", "--warmup-iters", "3"])
    return cmd


# Output parsing is deliberately anchored. Process wall time and diagnostic
# or cold-start timings cannot replace the synchronized training metric.
NUMBER = r"([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?\d+)?|\.[0-9]+(?:[eE][+-]?\d+)?)"
TIMING = re.compile(r"^\s*(?:Kernel[ _]*time\s*[:=]\s*|\[CORE\]\s+runtime\s*=\s*)"
                    + NUMBER + r"\s*(?:s(?:ec(?:onds?)?)?)?[ \t]*(?=\||$)", re.I | re.M)
TENSOR = re.compile(r"(?:峰值tensor使用|peak[ _]tensor|peak_allocated)\s*[:=：]\s*"
                    + NUMBER + r"\s*Mi?B\b", re.I)
CACHE = re.compile(r"(?:峰值cache使用|peak[ _]cache|allocator reserved)\s*[:=：]\s*"
                   + NUMBER + r"\s*Mi?B\b", re.I)
OOM = re.compile(r"out of memory|OutOfMemoryError|CUDNN_STATUS_ALLOC_FAILED|\bCUDA_ERROR_OUT_OF_MEMORY\b", re.I)


def metric(pattern, output):
    hits = pattern.findall(output)
    if hits:
        value = float(hits[-1])
        if math.isfinite(value):
            return value
    return None


def parse_result(code, output):
    secs = metric(TIMING, output)
    if code:
        status = "OOM" if OOM.search(output) else "FAILED"
    elif secs is None or secs <= 0:
        status = "OOM" if OOM.search(output) else "MISSING"
    else:
        status = "OK"
    labels = {int(i) for i in re.findall(r"(?m)^class c\s*=\s*(\d+)\s*:", output)}
    classes = len(labels) if labels and max(labels) + 1 == len(labels) else None
    return dict(status=status, exit_code=code, s=secs, peak_tensor_mb=metric(TENSOR, output),
                peak_cache_mb=metric(CACHE, output), num_classes=classes)


def own_pid(pid, root):
    while pid > 1:
        if pid == root:
            return True
        try:
            status = Path(f"/proc/{pid}/status").read_text()
            parent = int(re.search(r"(?m)^PPid:\s*(\d+)", status)[1])
        except (OSError, TypeError, ValueError):
            return False
        if parent == pid:
            break
        pid = parent
    return False


def monitor(proc, interval):
    """Sample GPU sharing without including sampling time in the training metric."""
    device = (ENV("GPU_MONITOR_DEVICE") or ENV("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    samples, others, seen, failed = [], set(), False, False
    if not interval or not shutil.which("nvidia-smi"):
        proc.wait()
        return "GPU_UNVERIFIED", "", []
    while proc.poll() is None:
        try:
            s = subprocess.run(["nvidia-smi", "-i", device, "--query-compute-apps=pid,used_gpu_memory",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True,
                               timeout=5, check=True)
        except (OSError, subprocess.SubprocessError):
            failed = True
            proc.wait()
            break
        own, other = [], []
        for row in s.stdout.splitlines():
            pid, _, mb = row.partition(",")
            if pid.strip().isdigit():
                if own_pid(int(pid), proc.pid):
                    seen = True
                    own.append(pid.strip())
                else:
                    others.add(pid.strip())
                    other.append(pid.strip() + ":" + mb.strip())
        samples.append(f"GPU_SAMPLE {datetime.now():%H:%M:%S} device={device} own={own} other={other}")
        try:
            proc.wait(timeout=interval)
        except subprocess.TimeoutExpired:
            pass
    state = "GPU_CONTENDED" if others else ("GPU_CLEAN" if seen and not failed else "GPU_UNVERIFIED")
    return state, ";".join(sorted(others)), samples


def run_once(a, c, entry, log, work, index, rep):
    print(f"[RUN {rep}/2] {c.tag} iters={c.count}/{c.full}")
    # Each process gets its own destination. No training output can overwrite
    # a user's result or a concurrently running sweep.
    with tempfile.TemporaryDirectory(prefix="dc_", dir=work) as temp:
        save = work / f"case{index:04d}_run{rep}" if a.keep_results else Path(temp)
        save.mkdir(exist_ok=True)
        cmd = command(a, c, entry, save)
        env = dict(os.environ, WANDB_SILENT="true", PYTHONWARNINGS="ignore", TQDM_DISABLE="1",
                   PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        with log.open("a+b") as f:
            f.write(f"\n[{datetime.now():%F %T}] {c.tag} repeat={rep}/2\nCMD: {shlex.join(cmd)}\n".encode())
            f.flush()
            start = f.tell()
            tic = time.monotonic()
            proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
            try:
                gpu, pids, samples = monitor(proc, a.monitor)
            except BaseException:
                proc.terminate()
                proc.wait()
                raise
            wall = time.monotonic() - tic
            f.seek(start)
            output = f.read().decode(errors="replace")
            r = parse_result(proc.returncode, output)
            r.update(wall_s=round(wall, 6), gpu_status=gpu, other_pids=pids)
            f.seek(0, os.SEEK_END)
            if samples:
                f.write(("\n" + "\n".join(samples)).encode())
            f.write(f"\n[RUN {rep}] {r}\n".encode())
    if r["status"] != "OK":
        print(f"[{r['status']}] exit={r['exit_code']} log={log}")
    return r



def summarize(c, runs, log):
    # Always record actual run order, including exit codes and failed readings.
    r1, r2 = runs if runs else ({}, {})
    states = [r.get("status") for r in (r1, r2)]
    ok = states == ["OK", "OK"]
    use_second = c.rule == "run2"
    if c.skip:
        status = "UNSUPPORTED"
    elif use_second:
        status = states[1]
    else:
        status = next((s for s in ("OOM", "FAILED", "MISSING") if s in states), "OK")

    def mean(field):
        v1, v2 = r1.get(field), r2.get(field)
        if ok and v1 is not None and v2 is not None:
            return (v1 + v2) / 2
        return None

    def selected(field):
        if status == "OK":
            return r2.get(field) if use_second else mean(field)
        return None

    secs = selected("s")
    total = secs * c.full / c.count if secs is not None else None
    equivalent = total / (c.k or 1) if total is not None else None
    gpu = [r.get("gpu_status") for r in (r1, r2)]
    gpu_status = ("GPU_CONTENDED" if "GPU_CONTENDED" in gpu else
                  "GPU_CLEAN" if gpu == ["GPU_CLEAN"] * 2 else "GPU_UNVERIFIED")
    row = dict(dataset=c.dataset, model=c.model, ipc=c.ipc, batch_real=c.real, tensorcore=c.tc,
               num_classes=r2.get("num_classes") or r1.get("num_classes"),
               layout=c.layout, algorithm=c.algorithm, case=c.kind, vfuse=c.vfuse, fuse_k=c.k or "",
               iteration=c.count, full_iteration=c.full, cli_iteration=c.count-1,
               iteration_scale=c.full / c.count, repeats=len(runs), success_count=states.count("OK"),
               status=status, selection=c.rule, mean_s=mean("s"), selected_s=secs,
               estimated_full_kernel_s=total, equivalent_kernel_s=equivalent,
               peak_tensor_mb=selected("peak_tensor_mb"), peak_cache_mb=selected("peak_cache_mb"),
               memory_scope="core" if c.algorithm == "optimalfuse" else "iteration",
               process_wall_s=selected("wall_s"), gpu_set_status=gpu_status if runs else "",
               skip_reason=c.skip, log=str(log or ""))
    for num, r in enumerate((r1, r2), 1):
        for key in ("status", "exit_code", "s", "peak_tensor_mb", "peak_cache_mb", "wall_s",
                    "gpu_status", "other_pids"):
            row[f"run{num}_{key}"] = r.get(key)
    return row


def cell(value):
    if isinstance(value, float):
        return format(value, ".12g")
    return value


def choose(candidates):
    """Choose by synchronized time per model. Memory follows the very same row."""
    good = [r for r in candidates if r["status"] == "OK"]
    if good:
        return min(good, key=lambda r: (r["equivalent_kernel_s"], r["fuse_k"]))
    if not candidates:
        return None
    if len({r["status"] for r in candidates}) == 1:
        return candidates[0]
    return {"status": "FAILED"}


def write_matrix(path, rows, a):
    # One pair of rows per layout. Total kernel seconds are never divided by K
    # in the primary columns. The two optional comparison values are on the right.
    groups = {}
    class_counts = {"CIFAR10": 10, "Tiny": 200}
    for c, row in rows:
        if row["status"] == "OK" and row["num_classes"]:
            class_counts[c.dataset] = row["num_classes"]
        slots = groups.setdefault(c.group, {})
        key = c.layout, c.algorithm, c.kind, c.vfuse
        slots.setdefault(key, []).append(row)
    headers = ["dataset", "model", "ipc", "batch", "batch_real", "tc", "layout", "metric", "original"]
    for alg in ("hfuse", "optimalfuse"):
        headers.extend([alg + x for x in ("_k2_no_vfuse", "_k2_vfuse", "_vmax", "_K")])
    headers.extend(["hfuse_vmax_equivalent_s", "optimalfuse_vmax_equivalent_s"])
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for (ds, model, ipc, real, tc), slots in groups.items():
            # Synthetic-set size is distinct from the per-class GM batch.
            # ImageNet may refer to a subset, so don't assume a class count.
            classes = class_counts.get(ds)
            batch = ipc * classes if classes else ""
            base = choose(slots.get(("base", "original", "baseline", ""), []))
            layouts = [l for l in ("bf", "ff") if any(key[0] == l for key in slots)] or ["base"]
            for layout in layouts:
                for label, field in (("kernel_s", "estimated_full_kernel_s"), ("peak_tensor_MiB", "peak_tensor_mb")):
                    def show(r):
                        if r is None:
                            return ""
                        if r["status"] != "OK":
                            return r["status"]
                        return cell(r[field]) if r[field] is not None else "MISSING"

                    line = [ds, model, ipc, batch, real, tc, layout, label,
                            show(base) if layout == layouts[0] else ""]
                    extra = []
                    for alg in ("hfuse", "optimalfuse"):
                        for vf in ("off", "on"):
                            line.append(show(choose(slots.get((layout, alg, "k2", vf), []))))
                        best = choose(slots.get((layout, alg, "vmax", "on"), []))
                        valid = best and best["status"] == "OK"
                        line.extend([show(best), best["fuse_k"] if valid else ""])
                        extra.append(cell(best["equivalent_kernel_s"]) if valid and label == "kernel_s" else "")
                    w.writerow(line + extra)



def campaign(a):
    if a.log_dir:
        dest = Path(a.log_dir).expanduser().resolve()
        dest.mkdir(parents=True, exist_ok=True)
        return dest
    root = Path(a.log_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not a.id:
        dest = root / f"idauto_{datetime.now():%m%d%H%M%S_%f}"
        dest.mkdir()
        return dest
    import fcntl
    with (root / ".benchmark_campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        found = [p for p in root.glob(f"id{a.id}_*") if p.is_dir() and re.fullmatch(rf"id{a.id}_\d{{8}}", p.name)]
        if len(found) > 1:
            raise ValueError("multiple directories for this --id, specify --log-dir")
        dest = found[0] if found else root / f"id{a.id}_{datetime.now():%m%d%H%M}"
        dest.mkdir(exist_ok=True)
        return dest


def reserve(root, name):
    # Reusing --id or LOG_DIR never truncates another invocation's summary.
    label = "_" + name if name else ""
    index = 0
    while True:
        suffix = label + (f"_{index}" if index else "")
        summary, matrix = (root / f"{stem}{suffix}.csv" for stem in ("summary", "matrix"))
        if not matrix.exists():
            try:
                summary.touch(exist_ok=False)
                return suffix, summary, matrix
            except FileExistsError:
                pass
        index += 1


def log_path(root, suffix, c):
    directory = root / ("Conv" if c.model == "ConvNet" else c.model) / ("Cifar" if c.dataset == "CIFAR10" else c.dataset)
    directory.mkdir(parents=True, exist_ok=True)
    kind = "VMAX" if c.kind == "vmax" else "Massive"
    return directory / f"DC_{kind}_{c.algorithm}_{c.layout.upper()}_TC{c.tc.upper()}{suffix}.txt"


def execute(a, entries, cases):
    root = campaign(a)
    suffix, summary, matrix = reserve(root, a.name)
    print(f"[LOG] {root}\n[SUMMARY] {summary}\n[MATRIX] {matrix}")
    rows = []
    work = Path(tempfile.mkdtemp(prefix="results" + suffix + "_", dir=root))
    if a.keep_results:
        print(f"[CHECKPOINTS] {work}")
    writer = None
    failures = 0
    try:
        with summary.open("a", newline="", encoding="utf-8") as f:
            for i, c in enumerate(cases, 1):
                log, runs = None, []
                if not c.skip:
                    log = log_path(root, suffix, c)
                    for rep in (1, 2):
                        runs.append(run_once(a, c, entries[c.algorithm], log, work, i, rep))
                    failures += int(any(r["status"] != "OK" for r in runs))
                row = summarize(c, runs, log.relative_to(root) if log else None)
                row.update(batch_train=a.batch_train, init=a.init, num_exp=a.num_exp)
                rows.append((c, row))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow({k: cell(v) for k, v in row.items()})
                f.flush()
                if log:
                    message = (f"[{c.rule.upper()}] {c.tag} status={row['status']} "
                               f"selected_s={cell(row['selected_s'])} full_kernel_s={cell(row['estimated_full_kernel_s'])} "
                               f"peak_tensor_mb={cell(row['peak_tensor_mb'])} {row['gpu_set_status']}")
                    print(message)
                    with log.open("a", encoding="utf-8") as out:
                        print(message, file=out)
    finally:
        if not a.keep_results and not any(work.iterdir()):
            work.rmdir()
        if rows:
            write_matrix(matrix, rows, a)
    print(f"[DONE] completed={sum(bool(r['repeats']) for _, r in rows)} "
          f"unsupported={sum(bool(c.skip) for c in cases)} sets_with_run_errors={failures}")
    return int(failures > 0 or all(c.skip for c in cases))


def main():
    a = options()
    entries = {name: entry_point(a, name) for name in FILES if any(alg == name for alg, _ in a.cases)}
    cases = list(plan(a, entries))
    if not cases:
        raise ValueError("no configurations match the selections")
    for alg, (path, models, layouts) in entries.items():
        if not path.exists():
            print(f"[INFO] {path.name} absent, preview uses the supplied interface")
        print(f"[ENTRY] {alg} {path} layouts={','.join(layouts) or 'baseline'} models={','.join(models)}")
    for reason in dict.fromkeys(c.skip for c in cases if c.skip):
        print(f"[UNSUPPORTED] {reason}. No substitute data will be used.")
    if any(c.model == "ConvNet" and c.dataset != "CIFAR10" and c.algorithm == "hfuse" for c in cases):
        print("[NOTE] The supplied Hfuse ConvNet requires 32x32 RGB. Check the selected dataset transforms.")
    count = sum(not c.skip for c in cases)
    print(f"[INFO] {count} configurations x 2 repeats = {2 * count} processes, "
          f"{len(cases)-count} unsupported. FF=run2, Original/BF=mean.")
    if a.dry_run:
        for c in cases:
            if not c.skip:
                cmd = command(a, c, entries[c.algorithm], "<run_dir>")
                print(f"[PLAN] {c.tag} repeats=2 select={c.rule} iters={c.count}/{c.full} CMD: {shlex.join(cmd)}")
        return 0 if count else 1
    return execute(a, entries, cases)


try:
    sys.exit(main())
except BrokenPipeError:
    sys.exit(0)
except (ValueError, OSError, SyntaxError) as exc:
    sys.exit(f"[ERROR] {exc}")
PYTHON
