#!/usr/bin/env bash
set -e
exec python "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/run_vfusemax_scan.py" "$@"
