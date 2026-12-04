#!/usr/bin/env bash
# Wait for an idle GPU, then start a Bash or Python task.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

GPU_ID="${GPU_ID:-0}"
INTERVAL="${INTERVAL:-10}"
MAX_USED_MB="${MAX_USED_MB:-1024}"
IDLE_CHECKS="${IDLE_CHECKS:-2}"

if (( $# == 0 )); then
    set -- take.py
fi

if ! [[ "$GPU_ID" =~ ^[0-9]+$ && "$INTERVAL" =~ ^[1-9][0-9]*$ && "$MAX_USED_MB" =~ ^[0-9]+$ && "$IDLE_CHECKS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid GPU_ID / INTERVAL / MAX_USED_MB / IDLE_CHECKS" >&2
    exit 2
fi

printf '[%s] Node: %s\n' "$(date)" "$(hostname)"
printf '[%s] Waiting for GPU %s; threshold=%s MiB, idle checks=%s\n' "$(date)" "$GPU_ID" "$MAX_USED_MB" "$IDLE_CHECKS"
printf '[%s] Task:' "$(date)"
printf ' %q' "$@"
printf '\n'

idle_count=0
while true; do
    # Compute PIDs exclude display-only Xorg/greeter processes.
    if ! pids=$(nvidia-smi -i "$GPU_ID" --query-compute-apps=pid --format=csv,noheader,nounits 2>&1); then
        echo "[$(date)] GPU process query failed: $pids"
        idle_count=0
    elif ! used=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits 2>&1); then
        echo "[$(date)] GPU memory query failed: $used"
        idle_count=0
    else
        # On graphics desktops, 100-400 MiB may remain occupied by Xorg.
        used="$(printf '%s\n' "$used" | head -n 1 | tr -d '[:space:]')"
        clean_pids="$(printf '%s' "$pids" | sed '/^[[:space:]]*$/d;/No running processes found/d')"
        if [[ -z "$clean_pids" && "$used" =~ ^[0-9]+$ ]] && (( used <= MAX_USED_MB )); then
            idle_count=$((idle_count + 1))
            echo "[$(date)] GPU appears idle ($used MiB); check $idle_count/$IDLE_CHECKS"
            if (( idle_count >= IDLE_CHECKS )); then
                export CUDA_VISIBLE_DEVICES="$GPU_ID"
                echo "[$(date)] Starting task on GPU $GPU_ID"
                case "$1" in
                    *.sh) exec bash "$@" ;;
                    *.py) exec python -u "$@" ;;
                    *)    exec "$@" ;;
                esac
            fi
        else
            idle_count=0
            echo "[$(date)] GPU busy: used=${used} MiB; compute PIDs=${clean_pids:-none}"
        fi
    fi
    sleep "$INTERVAL"

done
