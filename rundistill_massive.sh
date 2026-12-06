#!/usr/bin/env bash
# Massive distill time-test sweep, v17 (kernel-only; dataset-specific IPC; ImageNet added).
# ONE timing set per case: no --load_all, with --use-barrier.
# Kernel set repeats twice. Original -> Flex masks (1 / 11 / 10, v_fuse on/off) -> FWD time test.
# Default ConvNet only; other model blocks use unified Flex implementation when selected.
# ConvNet: bf=Conv Python file, ff=DataLayout Python file (neither receives --datalayout).
# ViT/ResNet18/VGG11: unified Python file, explicitly pass --datalayout=b_f or --datalayout=f_f.
# All cases use syn_steps=1; never test syn_steps=20.
# No checkpoint tests.
# IPC by dataset: CIFAR10 = 1,10,50,100; Tiny/ImageNet = 1,5,10.
# Tensor Core sweep: --TensorCore on|off|both (applies to Original, Original FWD and Flex).
#
# Examples:
#   bash rundistill_selective.sh --model vgg --dataset cifar10
#   bash rundistill_selective.sh --model conv --datasets tiny,imagenet --ipc 1,5,10 --cases original --TensorCore off --prefix /path/to/data
#   bash rundistill_massive_v17_tiny_imagenet_ipc.sh --model conv --dataset imagenet --layout bf
#   bash rundistill_massive_flex_only.sh --model conv --dataset tiny --layout ff --flex-only
#   bash rundistill_massive_v17_tiny_imagenet_ipc.sh --model conv --dataset cifar10 --layout both
#   bash rundistill_massive_v17_tiny_imagenet_ipc.sh --model all --dataset all

set -u
set -o pipefail

usage() {
  cat <<'HELP'
Usage:
  bash rundistill_massive_v17_tiny_imagenet_ipc.sh [--model conv|vit|resnet|vgg|all] [--dataset cifar10|tiny|imagenet|all]
  bash rundistill_selective.sh [--model conv|vit|resnet|vgg|all] [--datasets tiny,imagenet] [--ipc 1,5,10] [--cases original,flex,fwd,vfusemax] [--prefix PATH]

Examples:
  bash rundistill_massive_v17_tiny_imagenet_ipc.sh --model vgg --dataset cifar10
  bash rundistill_massive_v17_tiny_imagenet_ipc.sh --models vgg,resnet --dataset tiny
  bash rundistill_massive_v17_tiny_imagenet_ipc.sh --model conv --dataset imagenet --layout bf
  bash rundistill_massive_flex_only.sh --model conv --dataset tiny --layout ff --flex-only
  bash rundistill_massive_v17_tiny_imagenet_ipc.sh --model conv --dataset cifar10 --layout both
  bash rundistill_massive_v17_tiny_imagenet_ipc.sh --model all --dataset all
  bash rundistill_massive_tc.sh --model conv --dataset cifar10 --layout both --TensorCore both --flex-only
  bash rundistill_massive_tc.sh --model resnet --dataset tiny --layout both --TensorCore both --bf-tc-off-only
  bash rundistill_massive_v17_tiny_imagenet_ipc.sh --model conv --dataset tiny --layout both --name trialA
  LOG_DIR=testlog_custom bash rundistill_massive_v17_tiny_imagenet_ipc.sh --model vgg --dataset all

Default:
  --model conv
  --dataset cifar10
  --layout bf (all models; ConvNet selects a file, other models pass --datalayout to unified)
  --TensorCore off (on: add Python --TensorCore; both: separately test on/off for Original, Original FWD and Flex)
  --bf-tc-off-only: when layout=both and TensorCore=both, omit BF+TC-on only; keep Original and Original FWD on/off and FF on/off
  NOTE: Original FWD runs once per IPC per selected TC mode, independent of layout.
  --vfusemax / --no-vfusemax / --skip-max (omit large-K tests; other cases unaffected)
  --max-iter-divisor N (default: 5; max-only iteration = ceil(normal/N); recover estimated full time)
  --K N / --k N  override vfusemax K for selected family/families (N>=1)
  --family 1-1|1-0  run only that vfusemax family (default: both)
  --vfusemax-k11 N  override K for all-ones mask, N>=4
  --vfusemax-k10 N  override K for ones-zeros mask, N>=4
  K denotes number of ones; 1-0 generates K ones followed by K zeros.
  Extra CSV fields: fuse_k, normalized_kernel_s (raw mean / K),
    equivalent_iterations (K for 1-1, 2K for 1-0), equivalent_kernel_s.
  For vfusemax: mean_s=measured short run; estimated_full_kernel_s=mean_s*full_iter/test_iter.
  normalized_kernel_s and equivalent_kernel_s use estimated_full_kernel_s; memory is unscaled.
  --flex-only: skip Original and Original FWD; run only Flex cases (default: off)
   --original-only: run Original only; skip Flex, vfuse-max, and Original FWD
   --cases original|flex|fwd|vfusemax|all (comma-separated selections allowed)
       e.g. --cases original,fwd or --cases flex,vfusemax
       --cases flex runs ordinary masks only; --cases vfusemax runs large-K only
   --datasets tiny,imagenet (alias of --dataset; multi-dataset comma list)
   --ipc 1,5,10 (optional global IPC filter; each dataset still uses its own defaults)
   --mask 1,11,10 (which ordinary Flex mask families to run; default all)
   --vfuse on|off|both (ordinary Flex only; default both)
   --dry-run (print exact commands without running experiments; no TXT/CSV logs)
   --prefix PATH (default: /scratch/yguo25/files/mtt-distillation/)
       --buffer_path=PATH/buffer and --data_path=PATH/dataset
  --name LABEL (alias: --log-name; optional)
  LOG_DIR=testlog_massive_[LABEL_]YYYYMMDD_HHMMSS (override with LOG_DIR=...)
HELP
}

MODEL_SELECTION="${MODEL_SELECTION:-conv}"
DATASET_SELECTION="${DATASET_SELECTION:-cifar10}"
LAYOUT_SELECTION="${LAYOUT_SELECTION:-bf}"
TENSORCORE_SELECTION="${TENSORCORE_SELECTION:-off}"
LOG_NAME="${LOG_NAME:-}"
RUN_ID="${RUN_ID:-}"
LOG_ROOT="${LOG_ROOT:-.}"
LOG_HELPER="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/benchmark_log_paths.py"
FLEX_ONLY=0
ORIGINAL_ONLY=0
VFUSEMAX=1
VFUSEMAX_K11=""
VFUSEMAX_K10=""
VFUSE_K=""
VFUSE_FAMILY="both"
BF_TC_OFF_ONLY=0
CASE_SELECTION="${CASE_SELECTION:-all}"
IPC_SELECTION="${IPC_SELECTION:-all}"
MASK_SELECTION="${MASK_SELECTION:-all}"
VFUSE_SELECTION="${VFUSE_SELECTION:-both}"
DRY_RUN=0
# GPU contention audit: 0 disables sampling; default 2 seconds.
GPU_MONITOR_INTERVAL="${GPU_MONITOR_INTERVAL:-2}"
GPU_MONITOR_DEVICE="${GPU_MONITOR_DEVICE:-${CUDA_VISIBLE_DEVICES:-0}}"
GPU_MONITOR_DEVICE="${GPU_MONITOR_DEVICE%%,*}"
[[ "$GPU_MONITOR_DEVICE" =~ ^[0-9]+$ ]] || GPU_MONITOR_DEVICE=0
MAX_ITER_DIVISOR=5
DATA_PREFIX="${DATA_PREFIX:-/scratch/yguo25/files/mtt-distillation/}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --cases|--case)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "[ERROR] --cases needs a value" >&2; exit 2; }
      CASE_SELECTION="$2"; shift 2 ;;
    --cases=*|--case=*) CASE_SELECTION="${1#*=}"; shift ;;
    --ipc|--ipcs)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "[ERROR] --ipc needs a comma-separated list" >&2; exit 2; }
      IPC_SELECTION="$2"; shift 2 ;;
    --ipc=*|--ipcs=*) IPC_SELECTION="${1#*=}"; shift ;;
    --mask|--masks)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "[ERROR] --mask needs a value" >&2; exit 2; }
      MASK_SELECTION="$2"; shift 2 ;;
    --mask=*|--masks=*) MASK_SELECTION="${1#*=}"; shift ;;
    --vfuse)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "[ERROR] --vfuse needs on/off/both" >&2; exit 2; }
      VFUSE_SELECTION="$2"; shift 2 ;;
    --vfuse=*) VFUSE_SELECTION="${1#*=}"; shift ;;
    --prefix)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "[ERROR] --prefix requires a nonempty path" >&2; exit 2; }
      DATA_PREFIX="$2"; shift 2 ;;
    --prefix=*) DATA_PREFIX="${1#*=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --datasets)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "[ERROR] --datasets needs a comma-separated list" >&2; exit 2; }
      DATASET_SELECTION="$2"; shift 2 ;;
    --datasets=*) DATASET_SELECTION="${1#*=}"; shift ;;
    --model|--models|-m)
      if [ "$#" -lt 2 ]; then
        echo "[ERROR] $1 requires an argument: conv, vit, resnet, vgg, or all" >&2
        usage
        exit 1
      fi
      MODEL_SELECTION="$2"
      shift 2
      ;;
    --model=*|--models=*)
      MODEL_SELECTION="${1#*=}"
      shift
      ;;
    --dataset|-d)
      if [ "$#" -lt 2 ]; then
        echo "[ERROR] $1 requires an argument: cifar10, tiny, imagenet, or all" >&2
        usage
        exit 1
      fi
      DATASET_SELECTION="$2"
      shift 2
      ;;
    --dataset=*)
      DATASET_SELECTION="${1#*=}"
      shift
      ;;
    --layout|--layouts)
      if [ "$#" -lt 2 ]; then
        echo "[ERROR] $1 requires bf, ff, or both" >&2
        exit 1
      fi
      LAYOUT_SELECTION="$2"
      shift 2
      ;;
    --layout=*|--layouts=*)
      LAYOUT_SELECTION="${1#*=}"
      shift
      ;;
    --TensorCore|--tensorcore|--tensor-core)
      if [ "$#" -lt 2 ] || [[ "$2" == --* ]]; then
        echo "[ERROR] $1 requires on, off, or both" >&2
        exit 2
      fi
      TENSORCORE_SELECTION="$2"
      shift 2
      ;;
    --TensorCore=*|--tensorcore=*|--tensor-core=*)
      TENSORCORE_SELECTION="${1#*=}"
      shift
      ;;
    --bf-tc-off-only) BF_TC_OFF_ONLY=1; shift ;;
    --K|--k)
      if [[ $# -lt 2 || ! "$2" =~ ^[0-9]+$ || "$2" -lt 1 ]]; then
        echo "[ERROR] $1 requires integer >= 1" >&2; exit 2
      fi
      VFUSE_K="$2"; shift 2 ;;
    --K=*|--k=*)
      value="${1#*=}"
      if [[ ! "$value" =~ ^[0-9]+$ || "$value" -lt 1 ]]; then
        echo "[ERROR] --K requires integer >= 1" >&2; exit 2
      fi
      VFUSE_K="$value"; shift ;;
    --family)
      [[ $# -ge 2 && ( "$2" == "1-1" || "$2" == "1-0" ) ]] || { echo "[ERROR] --family must be 1-1 or 1-0" >&2; exit 2; }
      VFUSE_FAMILY="$2"; shift 2 ;;
    --family=*)
      VFUSE_FAMILY="${1#*=}"
      [[ "$VFUSE_FAMILY" == "1-1" || "$VFUSE_FAMILY" == "1-0" ]] || { echo "[ERROR] --family must be 1-1 or 1-0" >&2; exit 2; }
      shift ;;
    --vfusemax) VFUSEMAX=1; shift ;;
    --no-vfusemax|--skip-max) VFUSEMAX=0; shift ;;
    --max-iter-divisor|--max-iter-div)
      [[ $# -ge 2 && "$2" =~ ^[1-9][0-9]*$ ]] || { echo "[ERROR] $1 requires integer >= 1" >&2; exit 2; }
      MAX_ITER_DIVISOR="$2"; shift 2 ;;
    --max-iter-divisor=*|--max-iter-div=*)
      MAX_ITER_DIVISOR="${1#*=}"
      [[ "$MAX_ITER_DIVISOR" =~ ^[1-9][0-9]*$ ]] || { echo "[ERROR] --max-iter-divisor requires integer >= 1" >&2; exit 2; }
      shift ;;
    --vfusemax-k11|--vfusemax-k10)
      if [[ $# -lt 2 || ! "$2" =~ ^[0-9]+$ || "$2" -lt 4 ]]; then
        echo "[ERROR] $1 needs integer >= 4" >&2; exit 2
      fi
      if [[ "$1" == "--vfusemax-k11" ]]; then VFUSEMAX_K11="$2"; else VFUSEMAX_K10="$2"; fi
      shift 2 ;;
    --vfusemax-k11=*|--vfusemax-k10=*)
      key="${1%%=*}"; value="${1#*=}"
      if [[ ! "$value" =~ ^[0-9]+$ || "$value" -lt 4 ]]; then echo "[ERROR] $key needs integer >= 4" >&2; exit 2; fi
      if [[ "$key" == "--vfusemax-k11" ]]; then VFUSEMAX_K11="$value"; else VFUSEMAX_K10="$value"; fi
      shift ;;
    --flex-only)
      FLEX_ONLY=1
      shift
      ;;
    --original-only)
      ORIGINAL_ONLY=1
      shift
      ;;
    --id|--run-id)
      [[ $# -ge 2 && "$2" =~ ^[0-9]+$ ]] || { echo "[ERROR] --id requires an integer" >&2; exit 2; }
      RUN_ID="$2"; shift 2 ;;
    --id=*|--run-id=*) RUN_ID="${1#*=}"; shift ;;
    --log-root) [[ $# -ge 2 ]] || exit 2; LOG_ROOT="$2"; shift 2 ;;
    --log-root=*) LOG_ROOT="${1#*=}"; shift ;;
    --name|--log-name)
      if [ "$#" -lt 2 ] || [[ -z "$2" || "$2" == --* ]]; then
        echo '[ERROR] --name requires a nonempty label' >&2
        exit 2
      fi
      LOG_NAME="$2"
      shift 2
      ;;
    --name=*|--log-name=*)
      LOG_NAME="${1#*=}"
      shift
      ;;
    conv|ConvNet|convnet|vit|ViT|resnet|ResNet18|resnet18|vgg|VGG|vgg11|VGG11|all)
      MODEL_SELECTION="$1"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

normalize_model_selection() {
  local raw="${1//,/ }"
  local item
  local normalized=""

  for item in ${raw}; do
    case "${item,,}" in
      all)
        echo "ConvNet ViT ResNet18 VGG11"
        return 0
        ;;
      conv|convnet)
        normalized="${normalized} ConvNet"
        ;;
      vit)
        normalized="${normalized} ViT"
        ;;
      resnet|resnet18)
        normalized="${normalized} ResNet18"
        ;;
      vgg|vgg11)
        normalized="${normalized} VGG11"
        ;;
      "")
        ;;
      *)
        echo "[ERROR] unknown model selection: ${item}" >&2
        usage >&2
        exit 1
        ;;
    esac
  done

  if [ -z "${normalized}" ]; then
    echo "[ERROR] empty model selection" >&2
    usage >&2
    exit 1
  fi

  echo "${normalized# }"
}

normalize_dataset_selection() {
  local raw="${1//,/ }" item normalized="" token
  for item in $raw; do
    case "${item,,}" in
      cifar10|cifar) token="CIFAR10" ;;
      tiny|tinyimagenet|tiny-imagenet) token="Tiny" ;;
      imagenet|imagenet1k|imagenet-1k) token="ImageNet" ;;
      all) echo "CIFAR10 Tiny ImageNet"; return 0 ;;
      *) echo "[ERROR] unknown dataset selection: $item" >&2; return 1 ;;
    esac
    if [[ " $normalized " != *" $token "* ]]; then normalized="$normalized $token"; fi
  done
  [[ -n "$normalized" ]] || { echo "[ERROR] empty dataset selection" >&2; return 1; }
  echo "${normalized# }"
}

# Independent choices. Existing --original-only/--flex-only retained for compatibility.
normalize_cases() {
  local raw="${1//,/ }" item result=""
  for item in $raw; do
    case "${item,,}" in
      all) echo "original flex vfusemax fwd"; return 0 ;;
      original|flex|fwd|vfusemax) ;;
      *) echo "[ERROR] unknown case '$item' (original,flex,fwd,vfusemax,all)" >&2; return 1 ;;
    esac
    if [[ " $result " != *" $item "* ]]; then result="$result $item"; fi
  done
  [[ -n "$result" ]] || { echo "[ERROR] empty --cases" >&2; return 1; }
  echo "${result# }"
}

selected_case() { [[ " $SELECTED_CASES " == *" $1 "* ]]; }

normalize_mask_selection() {
  case "${1,,}" in
    all|both) echo "1 11 10"; return 0 ;;
  esac
  local raw="${1//,/ }" item result=""
  for item in $raw; do
    case "$item" in 1|11|10) ;; *) echo "[ERROR] unsupported --mask: '$item'" >&2; return 1 ;; esac
    if [[ " $result " != *" $item "* ]]; then result="$result $item"; fi
  done
  [[ -n "$result" ]] || { echo "[ERROR] empty --mask" >&2; return 1; }
  echo "${result# }"
}

filter_ipcs() {
  local defaults=("$@") raw="${IPC_SELECTION//,/ }" item result=() n
  if [[ "${IPC_SELECTION,,}" == all ]]; then printf '%s\n' "${defaults[@]}"; return 0; fi
  for item in $raw; do
    [[ "$item" =~ ^[1-9][0-9]*$ ]] || { echo "[ERROR] invalid IPC: $item" >&2; return 1; }
    for n in "${defaults[@]}"; do
      if [[ "$n" -eq "$item" ]]; then
        if [[ " ${result[*]} " != *" $n "* ]]; then result+=("$n"); fi
        break
      fi
    done
  done
  # If an IPC is not in the dataset defaults, do not introduce unplanned configurations.
  printf '%s\n' "${result[@]}"
}

if [[ -n "$LOG_NAME" && ! "$LOG_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo '[ERROR] --name must start with a letter/number and contain only letters, numbers, dots, underscores, or hyphens' >&2
  exit 2
fi

if [[ "$FLEX_ONLY" -eq 1 && "$ORIGINAL_ONLY" -eq 1 ]]; then
  echo "[ERROR] --flex-only and --original-only cannot be used together" >&2
  exit 2
fi

SELECTED_MODELS="$(normalize_model_selection "${MODEL_SELECTION}")" || exit 2
SELECTED_DATASETS="$(normalize_dataset_selection "${DATASET_SELECTION}")" || exit 2
SELECTED_CASES="$(normalize_cases "$CASE_SELECTION")" || exit 2
SELECTED_MASKS="$(normalize_mask_selection "$MASK_SELECTION")" || exit 2
case "${VFUSE_SELECTION,,}" in on|true|1) VFUSE_SELECTION=on ;; off|false|0) VFUSE_SELECTION=off ;; both) VFUSE_SELECTION=both ;; *) echo "[ERROR] --vfuse must be on, off, or both" >&2; exit 2 ;; esac
if [[ "$ORIGINAL_ONLY" -eq 1 ]]; then SELECTED_CASES="original"; fi
if [[ "$FLEX_ONLY" -eq 1 ]]; then SELECTED_CASES="flex vfusemax"; fi
if [[ "$VFUSEMAX" -eq 0 ]]; then SELECTED_CASES=" ${SELECTED_CASES} "; SELECTED_CASES="${SELECTED_CASES// vfusemax / }"; SELECTED_CASES="${SELECTED_CASES# }"; SELECTED_CASES="${SELECTED_CASES% }"; fi


case "${LAYOUT_SELECTION,,}" in
  bf|batch-first|batch_first) LAYOUT_SELECTION="bf" ;;
  ff|fuse-first|fuse_first) LAYOUT_SELECTION="ff" ;;
  both) LAYOUT_SELECTION="both" ;;
  *) echo "[ERROR] --layout must be bf, ff, or both (got: $LAYOUT_SELECTION)" >&2; exit 1 ;;
esac

case "${TENSORCORE_SELECTION,,}" in
  on|true|1) TENSORCORE_SELECTION="on" ;;
  off|false|0) TENSORCORE_SELECTION="off" ;;
  both) TENSORCORE_SELECTION="both" ;;
  *) echo "[ERROR] --TensorCore must be on, off, or both (got: $TENSORCORE_SELECTION)" >&2; exit 2 ;;
esac


LOG_DIR="$(python "$LOG_HELPER" campaign "$RUN_ID" "${LOG_DIR:-}" "$LOG_ROOT")" || exit 2
# One reserved TXT per model/dataset/type/layout/TC for this invocation.
declare -A GROUP_LOGS GROUP_CSVS

model_selected() {
  local target="$1"
  case " ${SELECTED_MODELS} " in
    *" ${target} "*) return 0 ;;
    *) return 1 ;;
  esac
}

DATASET=""
PIX_INIT="real"
# Normalize trailing slashes so --prefix /path/ and /path behave identically.
[[ -n "$DATA_PREFIX" ]] || { echo "[ERROR] --prefix cannot be empty" >&2; exit 2; }
while [[ "$DATA_PREFIX" != "/" && "$DATA_PREFIX" == */ ]]; do DATA_PREFIX="${DATA_PREFIX%/}"; done
BUFFER_PATH="${DATA_PREFIX}/buffer"
DATA_PATH="${DATA_PREFIX}/dataset"

ITERATION=350
MAX_EXPERTS=1
EXPERT_EPOCHS=1
MAX_START_EPOCH=1
DETACH_NUM=0

LR_IMG=1000
LR_LR=1e-05
LR_TEACHER=0.01

FUSE=1
KERNEL_SET_REPEATS=2
# All cases (including the FWD test) run only the kernel timing set; no ckpt cases.

ORIGINAL_FILE="distill_original_timeTest.py"
ORIGINAL_FWD_FILE="distill_original_fwdtimetest.py"
# IMPORTANT: both Original and Original FWDTEST must accept --use-barrier.

# Keep the ConvNet Flex implementation unchanged.
CONV_FLEX_FILE="distill_flexFuse_timeTest_conv.py"   # Change only if your actual ConvNet file has another name.
# Only FF ConvNet runs use this file. Neither ConvNet script accepts --datalayout.
CONV_DATALAYOUT_FLEX_FILE="distill_flexFuse_timeTest_conv_datalayout.py"
# Unified only: accepts --datalayout=b_f or --datalayout=f_f.

# All three non-ConvNet models share one Flex implementation; --model selects architecture.
UNIFIED_FLEX_FILE="distill_flexFuse_timeTest_unified.py"

# Default IPC sweep for CIFAR10 and ImageNet; all models share the dataset-specific sweep.
# ResNet18/VGG11 use Iteration=50 at all IPC.
CONV_IPC_LIST=(1 10 50 100)
VIT_IPC_LIST=(1 10 50 100)
RESNET_IPC_LIST=(1 10 50 1
00)
VGG_IPC_LIST=(1 10 50 100)

# Single syn_steps setting applies to Original, Flex, and FWDTEST alike.
SYN_STEPS=1

write_header() {
  local log_file="$1" model_label="$2" model_arg="$3" flex_file="$4" ipc_list_text="$5"
  local extra_note="${6:-}"
  : > "$log_file"
  cat >> "$log_file" <<EOF
============================================================
TIME TEST SWEEP START
START_TIME: $(date '+%Y-%m-%d %H:%M:%S')
MODEL BLOCK: ${model_label}
MODEL ARG: ${model_arg}
FLEX FILE: ${flex_file}
ORIGINAL FILE: ${ORIGINAL_FILE}
ORIGINAL FWDTEST FILE: ${ORIGINAL_FWD_FILE}
IPC_LIST: ${ipc_list_text}
SYN_STEPS: ${SYN_STEPS} (all cases)
DEFAULT_ITERATION: ${ITERATION}
SET_KERNEL_ONLY: --use-barrier, NO --load_all, repeats=${KERNEL_SET_REPEATS}
GPU_MONITOR: interval_s=${GPU_MONITOR_INTERVAL}, gpu_device=${GPU_MONITOR_DEVICE}, statuses=GPU_CLEAN/GPU_CONTENDED/GPU_UNVERIFIED (sampled, not a guarantee)
FLEX_ONLY: ${FLEX_ONLY}
FLEX_MASKS: 1 / 1 1 / 1 0; VFUSE: --v_fuse / --no-v_fuse
TENSORCORE_SELECTION: ${TENSORCORE_SELECTION} (Original + Original FWD + Flex; tc_on passes --TensorCore, tc_off omits it)
BF_TC_OFF_ONLY: ${BF_TC_OFF_ONLY} (when 1, skip BF tc_on)
VFUSEMAX: ${VFUSEMAX}; MAX_ITER_DIVISOR=${MAX_ITER_DIVISOR}; OVERRIDE_K11=${VFUSEMAX_K11:-auto}; OVERRIDE_K10=${VFUSEMAX_K10:-auto}
RUN_SELECTION: $(if [[ "$FLEX_ONLY" -eq 1 ]]; then echo "Flex only (Original and FWD skipped)"; else echo "Original -> Flex -> Original FWDTEST"; fi)
LOG_FILE: ${log_file}
CSV_FILE: ${SUMMARY_CSV}
NOTE: no ckpt or total-time cases; kernel-only timing for Original / Flex / FWDTEST.
EXTRA: ${extra_note}
============================================================

EOF
}

write_footer() {
  local log_file="$1"
  {
    echo ""
    echo "============================================================"
    echo "TIME TEST SWEEP END"
    echo "END_TIME: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "============================================================"
  } >> "$log_file"
}

common_args() {
  local ipc="$1"
  local syn_steps="$2"
  local model="$3"
  local iteration="${4:-${ITERATION}}"

  echo \
    --dataset="${DATASET}" \
    --pix_init="${PIX_INIT}" \
    --ipc="${ipc}" \
    --syn_steps="${syn_steps}" \
    --max_experts="${MAX_EXPERTS}" \
    --expert_epochs="${EXPERT_EPOCHS}" \
    --max_start_epoch="${MAX_START_EPOCH}" \
    --Iteration="${iteration}" \
    --detachNum="${DETACH_NUM}" \
    --lr_img="${LR_IMG}" \
    --lr_lr="${LR_LR}" \
    --lr_teacher="${LR_TEACHER}" \
    --buffer_path="${BUFFER_PATH}" \
    --data_path="${DATA_PATH}" \
    --model="${model}" \
    --Fuse="${FUSE}"
}

iteration_for_model_ipc() {
  local model_label="$1"
  local ipc="$2"

  if [ "${model_label}" = "ViT" ] && [ "${ipc}" -ge 50 ]; then
    echo "50"
  elif [ "${model_label}" = "ResNet18" ] || [ "${model_label}" = "VGG11" ]; then
    echo "50"
  else
    echo "${ITERATION}"
  fi
}

clean_output() {
  sed -u \
    -e '/Warning:/d' \
    -e '/warnings.warn/d' \
    -e '/FutureWarning/d' \
    -e '/UserWarning/d' \
    -e '/torch.cuda.amp.custom_fwd/d' \
    -e '/Triggered internally at/d' \
    -e '/SECURITY.md#untrusted-models/d' \
    -e '/weights_only=False/d' \
    -e '/Please consider converting the list/d' \
    -e '/Please open an issue/d' \
    -e '/^[[:space:]]*[0-9]\+%|/d' \
    -e '/^[[:space:]]*100%|/d' \
    -e '/^[[:space:]]*[0-9]\+it \[/d' \
    -e '/it\/s]/d' \
    -e '/it\/s/d'
}

# The log is authoritative; metric extraction is BEST EFFORT, not an exit condition.
# Prefer synchronized "Kernel time"; alternatively add syn_time + backward_time.
extract_metric() {
  local kind="$1" file="$2"
  awk -v kind="$kind" '
    function number(v) { return v ~ /^[-+]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][-+]?[0-9]+)?$/ }
    {
      low=tolower($0); val=$NF
      if (!number(val) && tolower(val)=="mb" && NF>1) val=$(NF-1)
      if (!number(val)) next
      if (kind=="kernel" && low ~ /^[[:space:]]*kernel[[:space:]_]*time/ && low !~ /without[[:space:]]+barrier/) kernel=val
      if (low ~ /^[[:space:]]*syn_time/) syn=val
      if (low ~ /^[[:space:]]*backward_time/) bwd=val
      if (kind=="cache" && (low ~ /峰值cache使用/ || low ~ /peak.cache/)) cache=val
      if (kind=="tensor" && (low ~ /峰值tensor使用/ || low ~ /peak.tensor/)) tensor=val
    }
    END {
      if (kind=="kernel") {
        if (kernel!="") print kernel
        else if (syn!="" && bwd!="") printf "%.9f\n", syn+bwd
      }
      else if (kind=="cache" && cache!="") print cache
      else if (kind=="tensor" && tensor!="") print tensor
    }
  ' "$file"
}

mean_of_two() {
  if [[ -n "$1" && -n "$2" ]]; then
    awk -v a="$1" -v b="$2" 'BEGIN {printf "%.9f", (a+b)/2}'
  fi
}

# Globals filled by run_cmd_once (no subshell, so run_set can inspect them).
RUN_EXIT=0
RUN_PRIMARY=""
RUN_WALL=""
RUN_CACHE=""
RUN_TENSOR=""
RUN_GPU_STATUS="GPU_UNVERIFIED"
RUN_OTHER_GPU_PIDS=""
RUN_GPU_SAMPLES=0

# Check whether a GPU process is a descendant of this sweep's Bash PID.
# Our Python may be launched through a pipeline; its PID is not the Bash PID.
gpu_pid_belongs_to_run() {
  local pid="$1" root="$2" parent depth=0
  while [[ "$pid" =~ ^[0-9]+$ ]] && (( pid > 1 && depth < 30 )); do
    [[ "$pid" == "$root" ]] && return 0
    parent="$(ps -o ppid= -p "$pid" 2>/dev/null)" || return 1
    parent="${parent//[[:space:]]/}"
    [[ "$parent" =~ ^[0-9]+$ ]] || return 1
    [[ "$parent" == "$pid" ]] && return 1
    pid="$parent"
    ((depth+=1))
  done
  return 1
}

# Writes periodic snapshots to a temporary file, which is appended to the
# existing model TXT log after each run (avoids interleaving with Python stdout).
gpu_monitor_loop() {
  local root_pid="$1" sample_file="$2" device="$3" interval="$4"
  local output rc pid mem own other status timestamp line
  while :; do
    timestamp="$(date '+%Y-%m-%d %H:%M:%S')"
    output="$(nvidia-smi -i "$device" --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits 2>/dev/null)"
    rc=$?
    if (( rc != 0 )); then
      printf 'GPU_SAMPLE | %s | status=GPU_UNVERIFIED | reason=nvidia_smi_failed
' "$timestamp" >> "$sample_file"
    else
      own=""; other=""; status="GPU_CLEAN"
      while IFS= read -r line; do
        pid="${line%%,*}"
        mem="${line#*,}"
        pid="${pid//[[:space:]]/}"
        mem="${mem//[[:space:]]/}"
        [[ "$pid" =~ ^[0-9]+$ ]] || continue
        if gpu_pid_belongs_to_run "$pid" "$root_pid"; then
          own="${own:+${own};}${pid}:${mem}MiB"
        else
          other="${other:+${other};}${pid}:${mem}MiB"
          status="GPU_CONTENDED"
        fi
      done <<< "$output"
      printf 'GPU_SAMPLE | %s | status=%s | own=%s | other=%s
' \
        "$timestamp" "$status" "${own:-none}" "${other:-none}" >> "$sample_file"
    fi
    sleep "$interval"
  done
}

summarize_gpu_samples() {
  local sample_file="$1" count failed contended
  count="$(grep -c '^GPU_SAMPLE' "$sample_file" 2>/dev/null || true)"
  failed="$(grep -c 'status=GPU_UNVERIFIED' "$sample_file" 2>/dev/null || true)"
  contended="$(grep -c 'status=GPU_CONTENDED' "$sample_file" 2>/dev/null || true)"
  RUN_GPU_SAMPLES="${count:-0}"
  RUN_OTHER_GPU_PIDS="$(sed -n 's/.* | other=//p' "$sample_file" | tr ';' '\n' | sed -n 's/^\([0-9][0-9]*\):.*/\1/p' | sort -un | paste -sd';' -)"
  if (( contended > 0 )); then RUN_GPU_STATUS="GPU_CONTENDED"
  elif (( count == 0 || failed > 0 )); then RUN_GPU_STATUS="GPU_UNVERIFIED"
  else RUN_GPU_STATUS="GPU_CLEAN"
  fi
}

run_cmd_once() {
  local log_file="$1" tag="$2" mode="$3" repeat_id="$4" repeat_total="$5"
  shift 5
  local mode_args=(--use-barrier)  # ALWAYS; never pass --load_all
  local metric_kind="kernel"

  local tmp_output
  tmp_output="$(mktemp "${log_file}.run.XXXXXX")"
  echo "[RUN] ${tag} | SET=${mode} | repeat ${repeat_id}/${repeat_total}"
  {
    echo "=============================="
    echo "$(date '+%Y-%m-%d %H:%M:%S') | ${tag} | SET=${mode} | REPEAT=${repeat_id}/${repeat_total}"
    echo "LOAD_ALL=0 BARRIER=1"
    printf 'CMD: WANDB_SILENT=true PYTHONWARNINGS=ignore TQDM_DISABLE=1 '
    printf '%q ' "$@" "${mode_args[@]}"
    printf '\n------------------------------\n'
  } >> "$log_file"

  local started ended monitor_tmp monitor_pid="" root_pid="$$"
  monitor_tmp="$(mktemp "${log_file}.gpu.XXXXXX")"
  RUN_GPU_STATUS="GPU_UNVERIFIED"; RUN_OTHER_GPU_PIDS=""; RUN_GPU_SAMPLES=0
  if [[ "$GPU_MONITOR_INTERVAL" =~ ^[0-9]+([.][0-9]+)?$ ]] &&
     [[ "$GPU_MONITOR_INTERVAL" != 0 && "$GPU_MONITOR_INTERVAL" != 0.0 ]]; then
    gpu_monitor_loop "$root_pid" "$monitor_tmp" "$GPU_MONITOR_DEVICE" "$GPU_MONITOR_INTERVAL" &
    monitor_pid=$!
  else
    printf 'GPU_SAMPLE | %s | status=GPU_UNVERIFIED | reason=monitor_disabled\n' "$(date '+%Y-%m-%d %H:%M:%S')" >> "$monitor_tmp"
  fi
  started="$(date +%s%N)"
  WANDB_SILENT=true PYTHONWARNINGS=ignore TQDM_DISABLE=1 PYTHONUNBUFFERED=1 \
    "$@" "${mode_args[@]}" 2>&1 | clean_output | tee -a "$log_file" > "$tmp_output"
  local statuses=("${PIPESTATUS[@]}")
  ended="$(date +%s%N)"
  if [[ -n "$monitor_pid" ]]; then
    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
  fi
  summarize_gpu_samples "$monitor_tmp"
  {
    echo "GPU_MONITOR_BEGIN: interval_s=${GPU_MONITOR_INTERVAL} device=${GPU_MONITOR_DEVICE} (sampled during the entire Python run)"
    cat "$monitor_tmp"
    echo "GPU_MONITOR_END: samples=${RUN_GPU_SAMPLES} status=${RUN_GPU_STATUS} other_gpu_pids=${RUN_OTHER_GPU_PIDS:-none}"
  } >> "$log_file"
  rm -f "$monitor_tmp"
  RUN_EXIT="${statuses[0]}"
  RUN_WALL="$(awk -v a="$started" -v b="$ended" 'BEGIN {printf "%.6f", (b-a)/1000000000}')"
  RUN_PRIMARY="$(extract_metric "$metric_kind" "$tmp_output")"
  RUN_CACHE="$(extract_metric cache "$tmp_output")"
  RUN_TENSOR="$(extract_metric tensor "$tmp_output")"
  rm -f "$tmp_output"

  {
    echo "EXIT_CODE: ${RUN_EXIT}"
    echo "PROCESS_WALL_SECONDS: ${RUN_WALL} (includes Python startup, data initialization and preload)"
    echo "PYTHON_${metric_kind^^}_SECONDS: ${RUN_PRIMARY:-N/A}"
    echo "PEAK_CACHE_MB: ${RUN_CACHE:-N/A}"
    echo "PEAK_TENSOR_MB: ${RUN_TENSOR:-N/A}"
    echo "GPU_STATUS: ${RUN_GPU_STATUS}"
    echo "OTHER_GPU_PIDS: ${RUN_OTHER_GPU_PIDS:-none}"
    echo "GPU_SAMPLE_COUNT: ${RUN_GPU_SAMPLES}"
    [[ "$RUN_EXIT" -eq 0 ]] || echo "ERROR: command failed with EXIT_CODE=${RUN_EXIT}"
    echo ""
  } >> "$log_file"
  if [[ "$RUN_EXIT" -ne 0 ]]; then
    echo "[ERROR] exit=${RUN_EXIT}: ${tag} | SET=${mode} | repeat ${repeat_id}/${repeat_total}"
  fi
  return 0  # Never mistake a change in printed fields for a failed experiment.
}

# One timing SET, exactly two repeats, summarize both in the TXT and CSV.
run_set() {
  local log_file="$1" tag="$2" mode="$3" model="$4" ipc="$5" steps="$6" iteration="$7" case_name="$8"
  shift 8
  local r successful=0 metric_1="" metric_2="" wall_1="" wall_2="" cache_1="" cache_2="" tensor_1="" tensor_2=""
  local repeats="$KERNEL_SET_REPEATS" metric_name="synchronized_kernel_time_s"
  local gpu_status_1="" gpu_status_2="" gpu_pid_1="" gpu_pid_2="" gpu_set_status="GPU_UNVERIFIED"
  for ((r=1; r<=repeats; r++)); do
    run_cmd_once "$log_file" "$tag" "$mode" "$r" "$repeats" "$@"
    if [[ "$r" -eq 1 ]]; then gpu_status_1="$RUN_GPU_STATUS"; gpu_pid_1="$RUN_OTHER_GPU_PIDS"; fi
    if [[ "$r" -eq 2 ]]; then gpu_status_2="$RUN_GPU_STATUS"; gpu_pid_2="$RUN_OTHER_GPU_PIDS"; fi
    if [[ "$RUN_EXIT" -eq 0 ]]; then
      ((successful+=1))
      if [[ "$r" -eq 1 ]]; then
        metric_1="$RUN_PRIMARY"; wall_1="$RUN_WALL"; cache_1="$RUN_CACHE"; tensor_1="$RUN_TENSOR"
      elif [[ "$r" -eq 2 ]]; then
        metric_2="$RUN_PRIMARY"; wall_2="$RUN_WALL"; cache_2="$RUN_CACHE"; tensor_2="$RUN_TENSOR"
      fi
    fi
  done
  local mean_metric="" mean_wall="" mean_cache="" mean_tensor=""
  if [[ "$gpu_status_1" == GPU_CONTENDED || "$gpu_status_2" == GPU_CONTENDED ]]; then
    gpu_set_status="GPU_CONTENDED"
  elif [[ "$gpu_status_1" == GPU_CLEAN && "$gpu_status_2" == GPU_CLEAN ]]; then
    gpu_set_status="GPU_CLEAN"
  fi
  # No partial mean: both repetitions must succeed and expose the field.
  if [[ "$successful" -eq 2 && "$repeats" -eq 2 ]]; then
    mean_metric="$(mean_of_two "$metric_1" "$metric_2")"
    mean_wall="$(mean_of_two "$wall_1" "$wall_2")"
    mean_cache="$(mean_of_two "$cache_1" "$cache_2")"
    mean_tensor="$(mean_of_two "$tensor_1" "$tensor_2")"
  fi
  {
    echo "[MEAN] ${tag} | SET=${mode} | SUCCEEDED=${successful}/${repeats} | ${metric_name}=${mean_metric:-N/A} | process_wall_s=${mean_wall:-N/A} | peak_cache_mb=${mean_cache:-N/A} | peak_tensor_mb=${mean_tensor:-N/A} | gpu_status=${gpu_set_status} | gpu_run1=${gpu_status_1:-GPU_UNVERIFIED} | gpu_run2=${gpu_status_2:-GPU_UNVERIFIED}"
    echo ""
  } >> "$log_file"
  echo "[MEAN] ${tag} | ${mode}: Python=${mean_metric:-N/A} s | process_wall=${mean_wall:-N/A} s (${successful}/${repeats} successful runs)"
  # Large-K vfusemax: run fewer outer iterations, then extrapolate to normal iteration count.
  # Keep mean_s (measured time) unchanged for auditability; normalized/equivalent timings
  # use the full-iteration estimate. GPU peak memory is NEVER scaled.
  local fuse_k="" normalized_kernel_s="" equivalent_iterations="" equivalent_kernel_s=""
  local full_iteration="" iteration_scale="" estimated_full_kernel_s=""
  if [[ "$case_name" =~ _vfusemax_k([0-9]+)_tc_(on|off)$ ]]; then
    fuse_k="${BASH_REMATCH[1]}"
    if [[ "$case_name" == *_mask_10_vfusemax_* ]]; then
      equivalent_iterations="$((2 * fuse_k))"
    else
      equivalent_iterations="$fuse_k"
    fi
    full_iteration="$(iteration_for_model_ipc "$model" "$ipc")"
    iteration_scale="$(awk -v full="$full_iteration" -v measured="$iteration" 'BEGIN {printf "%.9f", full/measured}')"
    if [[ -n "$mean_metric" ]]; then
      estimated_full_kernel_s="$(awk -v t="$mean_metric" -v full="$full_iteration" -v measured="$iteration" 'BEGIN {printf "%.9f", t*full/measured}')"
      equivalent_kernel_s="$(awk -v t="$estimated_full_kernel_s" -v n="$equivalent_iterations" 'BEGIN {printf "%.9f", t/n}')"
      normalized_kernel_s="$(awk -v t="$estimated_full_kernel_s" -v k="$fuse_k" 'BEGIN {printf "%.9f", t/k}')"
    fi
    echo "[VFUSEMAX] ${tag} | K=${fuse_k} | measured_iter=${iteration} | full_iter=${full_iteration} | scale=${iteration_scale} | measured_mean_kernel_s=${mean_metric:-N/A} | estimated_full_kernel_s=${estimated_full_kernel_s:-N/A} | normalized_kernel_s=${normalized_kernel_s:-N/A} | equivalent_iterations=${equivalent_iterations} | equivalent_kernel_s=${equivalent_kernel_s:-N/A} | peak_tensor_mb=${mean_tensor:-N/A} (unscaled)" >> "$log_file"
  fi
  # Original, Original FWD and Flex encode the TC setting in the case name.
  local tc_csv="baseline"
  if [[ "$case_name" == *_tc_on ]]; then tc_csv="on"; fi
  if [[ "$case_name" == *_tc_off ]]; then tc_csv="off"; fi
  # All fields are simple tags with no commas; no synthetic numbers for missing metrics.
  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$DATASET" "$model" "$ipc" "$steps" "$iteration" "$case_name" "$tc_csv" "$mode" "$repeats" "$successful" \
    "$metric_name" "$metric_1" "$metric_2" "$mean_metric" "$mean_wall" "$mean_cache" "$mean_tensor" "$wall_1" "$wall_2" "$fuse_k" "$normalized_kernel_s" "$equivalent_iterations" "$equivalent_kernel_s" "$full_iteration" "$iteration_scale" "$estimated_full_kernel_s" \
    "$gpu_status_1" "$gpu_status_2" "$gpu_set_status" "$gpu_pid_1" "$gpu_pid_2" \
    >> "$SUMMARY_CSV"
}

select_group_log() {
  local model="$1" case_name="$2" kind=Massive layout=BASELINE tc=NA key file flex_file
  if [[ "$case_name" =~ ^flex_(bf|ff)_ ]]; then layout="${BASH_REMATCH[1]}"; fi
  if [[ "$case_name" =~ _tc_(on|off)$ ]]; then tc="${BASH_REMATCH[1]}"; fi
  if [[ "$case_name" == *_vfusemax_* ]]; then kind=VMAX; fi
  key="$model/$DATASET/$kind/$layout/$tc"
  if [[ ! -v GROUP_LOGS[$key] ]]; then
    file="$(python "$LOG_HELPER" reserve "$LOG_DIR" "$model" "$DATASET" "$kind" "$layout" "$tc" "$LOG_NAME")" || exit 2
    GROUP_LOGS[$key]="$file"
    SUMMARY_CSV="$(python "$LOG_HELPER" csv "$file" summary)" || exit 2
    GROUP_CSVS[$key]="$SUMMARY_CSV"
    flex_file="$UNIFIED_FLEX_FILE"
    if [[ "$model" == ConvNet ]]; then
      flex_file="$CONV_FLEX_FILE"; [[ "$layout" != ff ]] || flex_file="$CONV_DATALAYOUT_FLEX_FILE"
    fi
    printf 'dataset,model,ipc,syn_steps,iteration,case,tensorcore,mode,repeats,success_count,metric_name,run1_s,run2_s,mean_s,process_wall_mean_s,peak_cache_mean_mb,peak_tensor_mean_mb,process_wall_run1_s,process_wall_run2_s,fuse_k,normalized_kernel_s,equivalent_iterations,equivalent_kernel_s,full_iteration,iteration_scale,estimated_full_kernel_s,gpu_run1_status,gpu_run2_status,gpu_set_status,gpu_run1_other_pids,gpu_run2_other_pids\n' > "$SUMMARY_CSV"
    write_header "$file" "$model" "$model" "$flex_file" "$CURRENT_IPCS" "type=$kind; layout=$layout; tc=$tc; cases=$SELECTED_CASES; vfuse=$VFUSE_SELECTION; masks=$SELECTED_MASKS; family=$VFUSE_FAMILY; run_id=${RUN_ID:-auto}"
    echo "[LOG] $file"
  fi
  ACTIVE_LOG="${GROUP_LOGS[$key]}"
  SUMMARY_CSV="${GROUP_CSVS[$key]}"
}

run_cmd() {
  local log_file="$1" tag="$2" model="$3" ipc="$4" steps="$5" iteration="$6" case_name="$7"
  shift 7
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[PLAN] model=%s dataset=%s ipc=%s case=%s CMD: ' "$model" "$DATASET" "$ipc" "$case_name"
    printf '%q ' "$@" --use-barrier
    printf '\n'
    return 0
  fi
  select_group_log "$model" "$case_name"
  run_set "$ACTIVE_LOG" "$tag" kernel "$model" "$ipc" "$steps" "$iteration" "$case_name" "$@"
}

run_original() {
  local log_file="$1" model_label="$2" model_arg="$3" ipc="$4" syn_steps="$5"
  local iteration="${6:-${ITERATION}}" tc_mode="${7:-off}"
  local tc_args=()
  case "$tc_mode" in
    on) tc_args=(--TensorCore) ;;
    off) ;;
    *) echo "[ERROR] unexpected Original TensorCore mode: ${tc_mode}" >&2; return 2 ;;
  esac
  local case_name="original_tc_${tc_mode}"
  local args=( $(common_args "$ipc" "$syn_steps" "$model_arg" "$iteration") )
  local tag="MODEL=${model_label} | IPC=${ipc} | SYN_STEPS=${syn_steps} | ITERATION=${iteration} | CASE=${case_name}"
  run_cmd "$log_file" "$tag" "$model_label" "$ipc" "$syn_steps" "$iteration" "$case_name" \
    python "$ORIGINAL_FILE" "${tc_args[@]}" "${args[@]}"
}

run_original_fwdtest() {
  local log_file="$1" model_label="$2" model_arg="$3" ipc="$4" syn_steps="$5"
  local iteration="${6:-${ITERATION}}" tc_mode="${7:-off}"
  local tc_args=()
  case "$tc_mode" in
    on) tc_args=(--TensorCore) ;;
    off) ;;
    *) echo "[ERROR] unexpected FWD TensorCore mode: ${tc_mode}" >&2; return 2 ;;
  esac
  local case_name="original_fwdtest_tc_${tc_mode}"
  local args=( $(common_args "$ipc" "$syn_steps" "$model_arg" "$iteration") )
  local tag="MODEL=${model_label} | IPC=${ipc} | SYN_STEPS=${syn_steps} | ITERATION=${iteration} | CASE=${case_name}"
  run_cmd "$log_file" "$tag" "$model_label" "$ipc" "$syn_steps" "$iteration" "$case_name" \
    python "$ORIGINAL_FWD_FILE" "${tc_args[@]}" "${args[@]}"
}

run_flex_case() {
  local log_file="$1" model_label="$2" model_arg="$3" flex_file="$4" ipc="$5" syn_steps="$6"
  local mask_string="$7" vfuse_arg="$8" case_prefix="${9:-flex}" iteration="${10:-${ITERATION}}"
  local mask_args=()
  read -r -a mask_args <<< "$mask_string"
  local mask_tag="${mask_string// /}" vfuse_tag="no_vfuse"
  [[ "$vfuse_arg" == "--v_fuse" ]] && vfuse_tag="vfuse"
  # Optional final argument after iteration: the actual Python datalayout flag.
  # Empty for ConvNet; unified receives explicit b_f/f_f.
  local datalayout_arg="${11:-}"
  local tc_mode="${12:-off}"
  local tc_args=()
  case "$tc_mode" in
    on) tc_args=(--TensorCore) ;;
    off) ;;
    *) echo "[ERROR] unexpected TensorCore mode: ${tc_mode}" >&2; return 2 ;;
  esac
  local case_name="${case_prefix}_mask_${mask_tag}_${vfuse_tag}_tc_${tc_mode}"
  local tag="MODEL=${model_label} | IPC=${ipc} | SYN_STEPS=${syn_steps} | ITERATION=${iteration} | CASE=${case_name}"
  local args=( $(common_args "$ipc" "$syn_steps" "$model_arg" "$iteration") )
  local layout_args=()
  if [[ -n "$datalayout_arg" ]]; then layout_args+=("$datalayout_arg"); fi
  run_cmd "$log_file" "$tag" "$model_label" "$ipc" "$syn_steps" "$iteration" "$case_name" \
    python "$flex_file" --fuse_mask_list "${mask_args[@]}" "$vfuse_arg" "${layout_args[@]}" "${tc_args[@]}" "${args[@]}"
}

# Conservative initial K for each model/dataset/IPC. An OOM stays marked as a failure;
# do NOT silently reduce K to 2 or 3 or reinterpret errors as valid benchmarks.
# CIFAR10 ConvNet IPC=1 uses requested 60/40; IPC=10 all-ones had OOM at 43.
choose_vfusemax_k() {
  local model="$1" dataset="$2" ipc="$3" mask="$4"
  local k11=4 k10=4
  if [[ "$dataset" == "CIFAR10" ]]; then
    case "$model" in
      ConvNet)
        case "$ipc" in
          1) k11=60; k10=40 ;;
          10) k11=32; k10=20 ;;
          50) k11=8; k10=6 ;;
          100) k11=4; k10=4 ;;
        esac ;;
      ViT|ResNet18|VGG11)
        case "$ipc" in
          1) k11=12; k10=10 ;;
          10) k11=6; k10=5 ;;
          *) k11=4; k10=4 ;;
        esac ;;
    esac
  elif [[ "$dataset" == "Tiny" ]]; then
    case "$ipc" in
      1) k11=8; k10=6 ;;
      *) k11=4; k10=4 ;;
    esac
  else  # ImageNet: start conservatively because spatial resolution and class count vary.
    k11=4; k10=4
  fi
  if [[ -n "$VFUSE_K" ]]; then k11="$VFUSE_K"; k10="$VFUSE_K"; fi
  if [[ -n "$VFUSEMAX_K11" ]]; then k11="$VFUSEMAX_K11"; fi
  if [[ -n "$VFUSEMAX_K10" ]]; then k10="$VFUSEMAX_K10"; fi
  if [[ "$mask" == "11" ]]; then echo "$k11"; else echo "$k10"; fi
}

run_vfusemax_case() {
  local log_file="$1" model_label="$2" model_arg="$3" flex_file="$4" ipc="$5" syn_steps="$6"
  local mask_kind="$7" case_prefix="$8" iteration="$9" datalayout_arg="${10}" tc_mode="${11}"
  local k family tc_args=() layout_args=()
  local full_iteration="$iteration"
  iteration="$(( (full_iteration + MAX_ITER_DIVISOR - 1) / MAX_ITER_DIVISOR ))"
  k="$(choose_vfusemax_k "$model_label" "$DATASET" "$ipc" "$mask_kind")"
  if ((k < 1)); then echo "[ERROR] vfusemax K must be >=1" >&2; return 2; fi
  if [[ "$mask_kind" == "11" ]]; then family="1-1"; else family="1-0"; fi
  case "$tc_mode" in
    on) tc_args=(--TensorCore) ;;
    off) ;;
    *) echo "[ERROR] invalid TC mode $tc_mode" >&2; return 2 ;;
  esac
  [[ -z "$datalayout_arg" ]] || layout_args+=("$datalayout_arg")
  local case_name="${case_prefix}_mask_${mask_kind}_vfusemax_k${k}_tc_${tc_mode}"
  local tag="MODEL=${model_label} | IPC=${ipc} | SYN_STEPS=${syn_steps} | ITERATION=${iteration} | FULL_ITERATION=${full_iteration} | CASE=${case_name}"
  local args=( $(common_args "$ipc" "$syn_steps" "$model_arg" "$iteration") )
  echo "[VFUSEMAX] model=$model_label dataset=$DATASET ipc=$ipc mask=$mask_kind K=$k tc=$tc_mode layout=$case_prefix iterations=${iteration}/${full_iteration} scale=$MAX_ITER_DIVISOR"
  run_cmd "$log_file" "$tag" "$model_label" "$ipc" "$syn_steps" "$iteration" "$case_name" \
    python "$flex_file" --K "$k" --family "$family" --v_fuse "${layout_args[@]}" "${tc_args[@]}" "${args[@]}"
}

run_model_block() {
  local log_file="$1" model_label="$2" model_arg="$3" flex_file="$4"
  shift 4
  local ipc_list=( "$@" )
  local ipc iteration syn_steps mask vfuse tc_mode
  local tc_modes=(off)
  case "$TENSORCORE_SELECTION" in
    on) tc_modes=(on) ;;
    both) tc_modes=(off on) ;;
  esac
  for ipc in "${ipc_list[@]}"; do
    iteration="$(iteration_for_model_ipc "$model_label" "$ipc")"
    # 1. Original: test TensorCore off/on as selected, independent of layout.
    if selected_case original; then
      for tc_mode in "${tc_modes[@]}"; do
        run_original "$log_file" "$model_label" "$model_arg" "$ipc" "$SYN_STEPS" "$iteration" "$tc_mode"
      done
    fi
    if ! selected_case flex && ! selected_case vfusemax && ! selected_case fwd; then
      continue
    fi
    # 2. Flex: apply --layout to ALL models.
    # Original and FWD are TC-specific once per IPC per TC mode (not per layout).
    local layout actual_flex actual_extra case_prefix
    local layouts=(bf)
    case "$LAYOUT_SELECTION" in
      ff) layouts=(ff) ;;
      both) layouts=(bf ff) ;;
    esac
    if selected_case flex || selected_case vfusemax; then
    for layout in "${layouts[@]}"; do
      actual_flex="$flex_file"
      actual_extra=""
      case_prefix="flex_${layout}"
      if [[ "$model_label" == "ConvNet" ]]; then
        # ConvNet selects the Python file; neither file has --datalayout.
        if [[ "$layout" == "ff" ]]; then
          actual_flex="$CONV_DATALAYOUT_FLEX_FILE"
        fi
      else
        # Unified implementation has an explicit --datalayout parser option.
        if [[ "$layout" == "ff" ]]; then
          actual_extra="--datalayout=f_f"
        else
          actual_extra="--datalayout=b_f"
        fi
      fi
      local layout_tc_modes=("${tc_modes[@]}")
      if [[ "$layout" == "bf" && "$BF_TC_OFF_ONLY" -eq 1 ]]; then
        layout_tc_modes=(off)
      fi
      if selected_case flex; then
      for mask in "1" "1 1" "1 0"; do
        local mask_compact="${mask// /}"
        [[ " $SELECTED_MASKS " == *" $mask_compact "* ]] || continue
        for vfuse in "--v_fuse" "--no-v_fuse"; do
          if [[ "$VFUSE_SELECTION" == on && "$vfuse" != --v_fuse ]]; then continue; fi
          if [[ "$VFUSE_SELECTION" == off && "$vfuse" != --no-v_fuse ]]; then continue; fi
          for tc_mode in "${layout_tc_modes[@]}"; do
            run_flex_case "$log_file" "$model_label" "$model_arg" "$actual_flex" "$ipc" \
              "$SYN_STEPS" "$mask" "$vfuse" "$case_prefix" "$iteration" "$actual_extra" "$tc_mode"
          done
        done
      done
      fi
      if selected_case vfusemax; then
        for mask in 11 10; do
          if [[ "$VFUSE_FAMILY" == "1-1" && "$mask" != 11 ]] || [[ "$VFUSE_FAMILY" == "1-0" && "$mask" != 10 ]]; then continue; fi
          for tc_mode in "${layout_tc_modes[@]}"; do
            run_vfusemax_case "$log_file" "$model_label" "$model_arg" "$actual_flex" "$ipc" \
              "$SYN_STEPS" "$mask" "$case_prefix" "$iteration" "$actual_extra" "$tc_mode"
          done
        done
      fi
    done
    fi
    # 3. Original FWD: test TensorCore off/on as selected.
    if selected_case fwd; then
      for tc_mode in "${tc_modes[@]}"; do
        run_original_fwdtest "$log_file" "$model_label" "$model_arg" "$ipc" "$SYN_STEPS" "$iteration" "$tc_mode"
      done
    fi
  done
}

run_dataset_tests() {
  DATASET="$1"
  local dataset_ipcs=(1 10 50 100)
  if [[ "$DATASET" == Tiny || "$DATASET" == ImageNet ]]; then dataset_ipcs=(1 5 10); fi
  mapfile -t dataset_ipcs < <(filter_ipcs "${dataset_ipcs[@]}")
  if [[ ${#dataset_ipcs[@]} -eq 0 ]]; then
    echo "[SKIP] DATASET=${DATASET} has no IPCs matching --ipc=${IPC_SELECTION}"
    return 0
  fi
  CURRENT_IPCS="${dataset_ipcs[*]}"
  local model flex_file
  for model in ConvNet ViT ResNet18 VGG11; do
    if model_selected "$model"; then
      flex_file="$UNIFIED_FLEX_FILE"
      [[ "$model" != ConvNet ]] || flex_file="$CONV_FLEX_FILE"
      run_model_block "" "$model" "$model" "$flex_file" "${dataset_ipcs[@]}"
    fi
  done
}

echo "[INFO] DATA_PREFIX=${DATA_PREFIX} BUFFER_PATH=${BUFFER_PATH} DATA_PATH=${DATA_PATH}"
echo "[INFO] LOG_DIR=${LOG_DIR} LOG_NAME=${LOG_NAME:-<none>}"
echo "[INFO] SELECTED_MODELS=${SELECTED_MODELS}"
echo "[INFO] SELECTED_DATASETS=${SELECTED_DATASETS}"
echo "[INFO] SELECTED_CASES=${SELECTED_CASES} IPC_FILTER=${IPC_SELECTION} MASKS=${SELECTED_MASKS} VFUSE=${VFUSE_SELECTION} DRY_RUN=${DRY_RUN}"
echo "[INFO] FLEX_ONLY=${FLEX_ONLY} (1 skips Original and Original FWD)"
echo "[INFO] ORIGINAL_ONLY=${ORIGINAL_ONLY} (1 runs Original only, without Original FWD)"
echo "[INFO] LAYOUT=${LAYOUT_SELECTION} (ConvNet: BF=${CONV_FLEX_FILE}, FF=${CONV_DATALAYOUT_FLEX_FILE}; unified: --datalayout=b_f/f_f)"
echo "[INFO] VFUSEMAX_K=${VFUSE_K:-auto} FAMILY=${VFUSE_FAMILY}"
echo "[INFO] VFUSEMAX=${VFUSEMAX} MAX_ITER_DIVISOR=${MAX_ITER_DIVISOR} K11=${VFUSEMAX_K11:-auto} K10=${VFUSEMAX_K10:-auto}"
echo "[INFO] BF_TC_OFF_ONLY=${BF_TC_OFF_ONLY} (1=skip BF TensorCore-on)"
echo "[INFO] TENSORCORE=${TENSORCORE_SELECTION} (Original+Original FWD+Flex; off omits --TensorCore; on passes --TensorCore)"

for dataset in ${SELECTED_DATASETS}; do
  run_dataset_tests "${dataset}"
done

for file in "${GROUP_LOGS[@]}"; do write_footer "$file"; done

echo "[DONE] Selected commands finished."
