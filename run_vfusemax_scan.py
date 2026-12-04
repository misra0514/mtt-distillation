#!/usr/bin/env python3
"""Standalone sequential K sweep for Flexible Fusion vfuse-max.

Measures two runs per K, beginning at K=2 and increasing by two by default. Stops each
(model,dataset,IPC,layout,TC,family) sweep at OOM, a stable throughput plateau,
a non-OOM error, or --max-k. Uses the same Python entrypoints and arguments as
rundistill_selective_prefix_k_family_fastmax.sh, but does not run ordinary Flex.
"""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from datetime import datetime
from benchmark_log_paths import campaign, reserve, csv_path
from contextlib import nullcontext, ExitStack

DATASETS = {"cifar10": "CIFAR10", "cifar": "CIFAR10",
            "tiny": "Tiny", "tinyimagenet": "Tiny", "tiny-imagenet": "Tiny",
            "imagenet": "ImageNet", "imagenette": "ImageNet"}
MODELS = {"conv": "ConvNet", "convnet": "ConvNet", "conv3": "ConvNet",
          "vit": "ViT", "resnet": "ResNet18", "resnet18": "ResNet18",
          "vgg": "VGG11", "vgg11": "VGG11"}
DEFAULT_IPCS = {"CIFAR10": [1, 10, 50, 100], "Tiny": [1, 5, 10], "ImageNet": [1, 5, 10]}
NUM_CLASSES = {"CIFAR10": 10, "Tiny": 200, "ImageNet": 10}  # ImageNet default subset is Imagenette.
METRICS = {
    "kernel_s": re.compile(r"(?im)^\s*Kernel\s+time\s*\([^\n]*?\)\s*:\s*([\d.eE+-]+)\s*$"),
    "peak_tensor_mb": re.compile(r"(?im)^\s*峰值tensor使用\s*:\s*([\d.eE+-]+)\s*MB\s*$|^\s*PEAK_TENSOR_MB\s*:\s*([\d.eE+-]+)\s*$"),
    "peak_cache_mb": re.compile(r"(?im)^\s*峰值cache使用\s*:\s*([\d.eE+-]+)\s*MB\s*$|^\s*PEAK_CACHE_MB\s*:\s*([\d.eE+-]+)\s*$"),
}
OOM_PATTERN = re.compile(r"(?:CUDA\s+out\s+of\s+memory|torch\.OutOfMemoryError|out\s+of\s+memory|CUBLAS_STATUS_ALLOC_FAILED)", re.I)
RUN_FIELDS = ["dataset", "model", "ipc", "batch", "layout", "tensorcore", "family", "K",
              "equivalent_iterations", "full_iteration", "test_iteration", "repeat",
              "exit_code", "status", "measured_kernel_s", "estimated_full_kernel_s",
              "peak_tensor_mb", "peak_cache_mb", "log_file", "command"]
SUMMARY_FIELDS = ["dataset", "model", "ipc", "batch", "layout", "tensorcore", "family", "K",
                  "equivalent_iterations", "full_iteration", "test_iteration", "iteration_scale",
                  "success_count", "status", "run1_measured_s", "run2_measured_s",
                  "mean_measured_kernel_s", "estimated_full_kernel_s", "equivalent_kernel_s",
                  "relative_throughput_speedup_vs_start_K", "peak_tensor_mean_mb", "peak_cache_mean_mb",
                  "stop_reason"]
STOP_FIELDS = ["dataset", "model", "ipc", "batch", "layout", "tensorcore", "family",
               "last_K", "best_K", "best_relative_speedup_vs_start_K", "best_equivalent_kernel_s", "reason"]


def parse_names(s, mapping, allow_all=True):
    names = []
    for raw in s.replace(" ", ",").split(","):
        if not raw:
            continue
        key = raw.lower()
        if key == "all" and allow_all:
            values = list(dict.fromkeys(mapping.values()))
        elif key in mapping:
            values = [mapping[key]]
        else:
            raise ValueError(f"unsupported choice: {raw}")
        for v in values:
            if v not in names:
                names.append(v)
    if not names:
        raise ValueError("empty selection")
    return names


def parse_option(s, choices):
    out = []
    for item in s.replace(" ", ",").split(","):
        key = item.lower()
        if key == "both" or key == "all":
            current = choices
        elif key in choices:
            current = [key]
        else:
            raise ValueError(f"unsupported choice: {item}")
        for v in current:
            if v not in out:
                out.append(v)
    return out


def extract_metrics(output):
    result = {}
    for key, pattern in METRICS.items():
        values = [a or b for a, b in pattern.findall(output)] if key != "kernel_s" else pattern.findall(output)
        if values:
            result[key] = float(values[-1])
    return result


def full_iteration(model, ipc, normal):
    return 50 if model in ("ResNet18", "VGG11") or (model == "ViT" and ipc >= 50) else normal


def cli():
    p = argparse.ArgumentParser(description="Adaptive vfuse-max K sweep; separate from ordinary Flex testing.")
    p.add_argument("--model", "--models", default="conv", help="conv, vit, resnet, vgg or all; comma lists allowed")
    p.add_argument("--dataset", "--datasets", default="cifar10", help="cifar10, tiny, imagenet or all")
    p.add_argument("--ipc", default="all", help="IPC list (e.g. 1,10,50), filtered by each dataset's defaults")
    p.add_argument("--layout", default="both", help="bf, ff, or both")
    p.add_argument("--TensorCore", "--tensorcore", dest="tc", default="both", help="on, off or both")
    p.add_argument("--family", default="both", help="1-1, 1-0 or both")
    p.add_argument("--start-k", type=int, default=2, help="first K (default 2)")
    p.add_argument("--k-step", type=int, default=2, help="K increment per test (default 2)")
    p.add_argument("--max-k", type=int, default=128, help="hard limit even if no OOM/plateau (default 128)")
    p.add_argument("--plateau-window", type=int, default=6, help="number of recent successful K values to evaluate (default 6)")
    p.add_argument("--plateau-tol", type=float, default=0.02, help="max relative speedup range within window (default 0.02=2%%)")
    p.add_argument("--min-plateau-k", type=int, default=12, help="do not stop for plateau before this K (default 12)")
    p.add_argument("--max-iter-divisor", type=int, default=5, help="run ceil(normal Iteration / divisor) (default 5)")
    p.add_argument("--iteration", type=int, default=350, help="normal Conv/ViT Iteration (default 350)")
    p.add_argument("--prefix", default=os.environ.get("DATA_PREFIX", "/scratch/yguo25/files/mtt-distillation/"))
    p.add_argument("--id", "--run-id", default=os.environ.get("RUN_ID", ""), help="shared campaign ID")
    p.add_argument("--log-root", default=os.environ.get("LOG_ROOT", "."))
    p.add_argument("--name", default="", help="log label")
    p.add_argument("--output-dir", default="", help="directory for CSV and per-case TXT logs")
    p.add_argument("--python", default=sys.executable, help="Python executable for model launch")
    p.add_argument("--conv-bf-file", default="distill_flexFuse_timeTest_conv.py")
    p.add_argument("--conv-ff-file", default="distill_flexFuse_timeTest_conv_datalayout.py")
    p.add_argument("--unified-file", default="distill_flexFuse_timeTest_unified.py")
    p.add_argument("--dry-run", action="store_true", help="print example starting-K commands and exit")
    a = p.parse_args()
    if a.start_k < 1 or a.k_step < 1 or a.max_k < a.start_k or a.max_iter_divisor < 1 or a.iteration < 1:
        p.error("K, k-step, and Iteration limits must be positive; max-k >= start-k")
    if a.plateau_window < 3 or a.plateau_tol <= 0 or a.min_plateau_k < a.start_k:
        p.error("plateau-window >=3, tolerance >0, and min-plateau-k >= start-k required")
    try:
        a.models = parse_names(a.model, MODELS)
        a.datasets = parse_names(a.dataset, DATASETS)
        a.layouts = parse_option(a.layout, ["bf", "ff"])
        a.tcs = parse_option(a.tc, ["off", "on"])
        a.families = parse_option(a.family, ["1-1", "1-0"])
        if a.ipc.lower() == "all":
            a.ipcs = None
        else:
            a.ipcs = set(int(x) for x in a.ipc.replace(" ", ",").split(",") if x)
            if not a.ipcs or min(a.ipcs) < 1:
                raise ValueError("IPC values must be positive")
    except ValueError as e:
        p.error(str(e))
    return a


def create_command(a, model, dataset, ipc, layout, tc, family, k, test_iter):
    script = (a.conv_bf_file if layout == "bf" else a.conv_ff_file) if model == "ConvNet" else a.unified_file
    args = [a.python, script, "--K", str(k), "--family", family, "--v_fuse"]
    if model != "ConvNet":
        args.append("--datalayout=" + ("b_f" if layout == "bf" else "f_f"))
    if tc == "on":
        args.append("--TensorCore")
    prefix = Path(a.prefix).expanduser()
    args += [f"--dataset={dataset}", "--pix_init=real", f"--ipc={ipc}", "--syn_steps=1",
             "--max_experts=1", "--expert_epochs=1", "--max_start_epoch=1",
             f"--Iteration={test_iter}", "--detachNum=0", "--lr_img=1000",
             "--lr_lr=1e-05", "--lr_teacher=0.01",
             f"--buffer_path={prefix / 'buffer'}", f"--data_path={prefix / 'dataset'}",
             f"--model={model}", "--Fuse=1", "--use-barrier"]
    return args


def plateau_reached(speedups, k, a):
    if k < a.min_plateau_k or len(speedups) < a.plateau_window:
        return False
    recent = speedups[-a.plateau_window:]
    # A low-variance window is a stable *relative throughput* plateau.
    # It also requires the window's best to be < tol above its first point,
    # avoiding a false plateau for small but persistently improving results.
    avg = sum(recent) / len(recent)
    return (max(recent) - min(recent)) / avg <= a.plateau_tol and (max(recent) - recent[0]) / recent[0] <= a.plateau_tol


def run():
    a = cli()
    tasks = []
    for model in a.models:
        for dataset in a.datasets:
            for ipc in DEFAULT_IPCS[dataset]:
                if a.ipcs is not None and ipc not in a.ipcs:
                    continue
                for layout in a.layouts:
                    for tc in a.tcs:
                        for family in a.families:
                            tasks.append((model, dataset, ipc, layout, tc, family))
    if not tasks:
        raise SystemExit("[ERROR] no matching tasks (check --ipc)")
    if a.dry_run:
        print(f"[DRY RUN] {len(tasks)} independent sweep(s), K={a.start_k}..{a.max_k}, step={a.k_step}, two runs per K")
        for model, ds, ipc, layout, tc, family in tasks:
            it = full_iteration(model, ipc, a.iteration)
            test = max(1, math.ceil(it / a.max_iter_divisor))
            cmd = create_command(a, model, ds, ipc, layout, tc, family, a.start_k, test)
            print(f"[PLAN] {model} {ds} IPC={ipc} Batch={ipc*NUM_CLASSES[ds]} {layout} TC={tc} family={family}: {shlex.join(cmd)}")
        return
    base = campaign(a.id, a.output_dir or os.environ.get("LOG_DIR", ""), a.log_root)
    print(f"[INFO] output: {base.resolve()}", flush=True)
    # Detailed output and summaries in one TXT per layout/TC; CSVs are grouped alongside.
    compat_handles = {}
    compat_writers = {}
    compat_fields = ["dataset", "model", "ipc", "syn_steps", "iteration", "case", "tensorcore",
                     "mode", "repeats", "success_count", "metric_name", "run1_s", "run2_s", "mean_s",
                     "peak_cache_mean_mb", "peak_tensor_mean_mb", "fuse_k", "equivalent_iterations",
                     "equivalent_kernel_s", "full_iteration", "iteration_scale", "estimated_full_kernel_s",
                     "status", "stop_reason", "layout", "family", "relative_throughput_speedup_vs_start_K"]
    def compat_writer(model, dataset, layout, tc):
        key = (model, dataset, layout, tc)
        if key not in compat_writers:
            path = reserve(base, model, dataset, "VMAX", layout, tc, a.name)
            txt_file = path.open("a", encoding="utf-8")
            csv_file = csv_path(path).open("w", newline="", encoding="utf-8")
            writer = csv.DictWriter(csv_file, fieldnames=compat_fields)
            writer.writeheader()
            csv_file.flush()
            txt_file.write(f"TIME TEST SWEEP START\nMODEL BLOCK: {model}\nDATASET: {dataset}\n"
                           f"LAYOUT: {layout}\nTENSORCORE: {tc}\nVMAX K scan; start={a.start_k} step={a.k_step}, repeats=2; "
                           f"--use-barrier; max iteration divisor={a.max_iter_divisor}\n"
                           "Each CASE is one K; full time is an estimate, not a full-length measurement.\n\n")
            txt_file.flush()
            extra = [csv_path(path, suffix).open("w", newline="", encoding="utf-8")
                     for suffix in ("runs", "scan", "stop_reasons")]
            extra_w = [csv.DictWriter(f, fieldnames=fields) for f, fields in zip(extra, (RUN_FIELDS, SUMMARY_FIELDS, STOP_FIELDS))]
            for f, w in zip(extra, extra_w):
                w.writeheader(); f.flush()
            compat_handles[key] = (txt_file, csv_file, path, extra, extra_w)
            compat_writers[key] = writer
        return (compat_writers[key], *compat_handles[key])
    if True:  # preserve original sweep loop indentation
        for idx, (model, dataset, ipc, layout, tc, family) in enumerate(tasks, 1):
            normal = full_iteration(model, ipc, a.iteration)
            test = max(1, math.ceil(normal / a.max_iter_divisor))
            scale = normal / test
            batch = ipc * NUM_CLASSES[dataset]
            nid = f"{model}_{dataset}_ipc{ipc}_{layout}_tc{tc}_{family.replace('-', '')}"
            compat_w, compat_txt, compat_csv, log_file, extra, extra_w = compat_writer(model, dataset, layout, tc)
            run_f, summary_f, stop_f = extra
            run_w, summary_w, stop_w = extra_w
            compat_txt.write(f"\n[SWEEP {idx}/{len(tasks)}] {nid} Batch={batch} Iteration={test}/{normal}\n")
            compat_txt.flush()
            best_speedup, best_k, best_equivalent = -1.0, None, None
            initial_equivalent = None
            speeds = []
            last_k = a.start_k
            reason = f"max_k={a.max_k} (last sampled K)"
            print(f"\n[SWEEP {idx}/{len(tasks)}] {nid} Batch={batch} Iteration={test}/{normal}", flush=True)
            with nullcontext(compat_txt) as log:
                for k in range(a.start_k, a.max_k + 1, a.k_step):
                    last_k = k
                    equivalent_iterations = k if family == "1-1" else 2 * k
                    cmd = create_command(a, model, dataset, ipc, layout, tc, family, k, test)
                    measurements = []
                    status = "OK"
                    for rep in (1, 2):
                        print(f"  [K={k} repeat={rep}/2]", flush=True)
                        log.write(f"\n=== K={k} REPEAT={rep}/2 ===\nCMD: {shlex.join(cmd)}\n")
                        log.flush()
                        try:
                            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                                  encoding="utf-8", errors="replace", check=False)
                            output, exit_code = proc.stdout, proc.returncode
                        except OSError as e:
                            output, exit_code = str(e), 127
                        log.write(output + f"\nEXIT_CODE: {exit_code}\n")
                        log.flush()
                        met = extract_metrics(output)
                        this_status = "OK" if exit_code == 0 and "kernel_s" in met and "peak_tensor_mb" in met else (
                            "OOM" if exit_code != 0 and OOM_PATTERN.search(output) else "ERROR")
                        run_w.writerow(dict(dataset=dataset, model=model, ipc=ipc, batch=batch, layout=layout,
                                           tensorcore=tc, family=family, K=k, equivalent_iterations=equivalent_iterations,
                                           full_iteration=normal, test_iteration=test, repeat=rep,
                                           exit_code=exit_code, status=this_status,
                                           measured_kernel_s=met.get("kernel_s", ""),
                                           estimated_full_kernel_s=met["kernel_s"] * scale if "kernel_s" in met else "",
                                           peak_tensor_mb=met.get("peak_tensor_mb", ""),
                                           peak_cache_mb=met.get("peak_cache_mb", ""),
                                           log_file=str(log_file), command=shlex.join(cmd)))
                        run_f.flush()
                        if this_status != "OK":
                            status = this_status
                            break  # Do not pointlessly repeat known OOM/error.
                        measurements.append(met)
                    successful = len(measurements)
                    entry = dict(dataset=dataset, model=model, ipc=ipc, batch=batch, layout=layout,
                                 tensorcore=tc, family=family, K=k, equivalent_iterations=equivalent_iterations,
                                 full_iteration=normal, test_iteration=test, iteration_scale=scale,
                                 success_count=successful, status=status,
                                 run1_measured_s=measurements[0]["kernel_s"] if successful > 0 else "",
                                 run2_measured_s=measurements[1]["kernel_s"] if successful > 1 else "")
                    if successful == 2:
                        mean = sum(m["kernel_s"] for m in measurements) / 2
                        estimated_full = mean * scale
                        equivalent_time = estimated_full / equivalent_iterations
                        if initial_equivalent is None:
                            initial_equivalent = equivalent_time
                        speedup = initial_equivalent / equivalent_time
                        speeds.append(speedup)
                        if speedup > best_speedup:
                            best_speedup, best_k, best_equivalent = speedup, k, equivalent_time
                        entry.update(mean_measured_kernel_s=mean, estimated_full_kernel_s=estimated_full,
                                     equivalent_kernel_s=equivalent_time,
                                     relative_throughput_speedup_vs_start_K=speedup,
                                     peak_tensor_mean_mb=sum(m["peak_tensor_mb"] for m in measurements)/2,
                                     peak_cache_mean_mb=(sum(m.get("peak_cache_mb", 0) for m in measurements)/2
                                                         if all("peak_cache_mb" in m for m in measurements) else ""))
                        if plateau_reached(speeds, k, a):
                            reason = f"PLATEAU window={a.plateau_window} tol={a.plateau_tol:.2%}"
                            entry["stop_reason"] = reason
                        print(f"    mean={mean:.5f}s, full-est={estimated_full:.5f}s, "
                              f"equiv={equivalent_time:.5f}s, relative-speedup={speedup:.3f}x; "
                              f"peak={entry['peak_tensor_mean_mb']:.1f}MB", flush=True)
                    else:
                        reason = status
                        entry["stop_reason"] = reason
                        print(f"    STOP {status}, see {log_file}", flush=True)
                    summary_w.writerow(entry)
                    summary_f.flush()
                    compat_case = f"flex_{layout}_mask_{'11' if family == '1-1' else '10'}_vfusemax_k{k}_tc_{tc}"
                    compat_entry = dict(dataset=dataset, model=model, ipc=ipc, syn_steps=1,
                                        iteration=test, case=compat_case, tensorcore=tc,
                                        mode="kernel", repeats=2, success_count=successful,
                                        metric_name="synchronized_kernel_time_s",
                                        run1_s=entry.get("run1_measured_s", ""),
                                        run2_s=entry.get("run2_measured_s", ""),
                                        mean_s=entry.get("mean_measured_kernel_s", ""),
                                        peak_cache_mean_mb=entry.get("peak_cache_mean_mb", ""),
                                        peak_tensor_mean_mb=entry.get("peak_tensor_mean_mb", ""),
                                        fuse_k=k, equivalent_iterations=equivalent_iterations,
                                        equivalent_kernel_s=entry.get("equivalent_kernel_s", ""),
                                        full_iteration=normal, iteration_scale=scale,
                                        estimated_full_kernel_s=entry.get("estimated_full_kernel_s", ""),
                                        status=status, stop_reason=entry.get("stop_reason", ""),
                                        layout=layout, family=family,
                                        relative_throughput_speedup_vs_start_K=entry.get("relative_throughput_speedup_vs_start_K", ""))
                    compat_w.writerow(compat_entry)
                    compat_csv.flush()
                    compat_txt.write(
                        f"[MEAN] MODEL={model} | IPC={ipc} | BATCH={batch} | "
                        f"CASE={compat_case} | K={k} | REPEATS={successful}/2 | "
                        f"Kernel={entry.get('mean_measured_kernel_s', 'N/A')} s | "
                        f"Estimated_full={entry.get('estimated_full_kernel_s', 'N/A')} s | "
                        f"Equivalent={entry.get('equivalent_kernel_s', 'N/A')} s | "
                        f"PeakTensor={entry.get('peak_tensor_mean_mb', 'N/A')} MB | "
                        f"STATUS={status} | RAW_LOG={log_file}\n")
                    compat_txt.flush()
                    if entry.get("stop_reason"):
                        break
                compat_txt.write(f"[STOP] MODEL={model} IPC={ipc} layout={layout} tc={tc} family={family} "
                                 f"K={last_k} best_K={best_k} reason={reason}\n\n")
                compat_txt.flush()
                stop_w.writerow(dict(dataset=dataset, model=model, ipc=ipc, batch=batch, layout=layout,
                                    tensorcore=tc, family=family, last_K=last_k, best_K=best_k or "",
                                    best_relative_speedup_vs_start_K=best_speedup if best_k is not None else "",
                                    best_equivalent_kernel_s=best_equivalent if best_k is not None else "",
                                    reason=reason))
                stop_f.flush()
                print(f"  [STOP] {reason} at K={last_k}; best K={best_k}, speedup={best_speedup:.3f}x", flush=True)
    for txt_f, csv_f, _, extra, _ in compat_handles.values():
        txt_f.write("TIME TEST SWEEP END\n")
        txt_f.close()
        csv_f.close()
        for f in extra: f.close()
    print(f"\n[DONE] CSV and TXT logs saved in {base.resolve()}")


if __name__ == "__main__":
    run()
