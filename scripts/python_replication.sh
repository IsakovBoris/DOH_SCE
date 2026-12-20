#!/usr/bin/env bash
# Keep all runtime writes inside the selected project. Reuse the architecture probe.
set -euo pipefail
replication_root="$(cd "$(dirname "$0")/.." && pwd)"
export DOH_PYTHON="${DOH_PYTHON:-$replication_root/.venv-ae-replication-arm64/bin/python}"
if [ ! -x "$DOH_PYTHON" ]; then
  printf '%s\n' 'Replication environment missing. See docs/AUTOENCODER_REPLICATION_RU.md.' >&2
  exit 2
fi
export TF_CPP_MIN_LOG_LEVEL=2
export TF_DETERMINISTIC_OPS=1
export TF_NUM_INTRAOP_THREADS=1
export TF_NUM_INTEROP_THREADS=1
export CUDA_VISIBLE_DEVICES=-1
export KERAS_HOME="$replication_root/.runtime/keras"
export PYTHONHASHSEED=0
exec bash "$replication_root/scripts/python_research.sh" "$@"
