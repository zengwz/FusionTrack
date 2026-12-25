#!/usr/bin/env bash
# Default command of the image: arrange the data once, track the 11 KITTI
# validation sequences with config/fusion_mot.yaml, evaluate, compare.
# Extra arguments go to run_tracker.py, for example: --set motion_model=CV
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
data="${FUSIONTRACK_DATA:-/data}"
out="${FUSIONTRACK_OUT:-/out}"
if [ ! -f "$data/downloads/data.zip" ]; then
  echo "No data in $data: run docker/fetch_data.sh first, and mount the folder." >&2
  exit 2
fi
if [ ! -f "$data/gt/evaluate_tracking.seqmap.training" ]; then
  python3 "$here/prepare_data.py" "$data"
fi
python3 -W ignore "$here/run_tracker.py" --data "$data" --work "$out" "$@"
python3 -W ignore "$here/check_result.py" --data "$data" --work "$out"
