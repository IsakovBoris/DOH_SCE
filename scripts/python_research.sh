#!/usr/bin/env bash
# Run project Python with matching binary architecture and bounded BLAS threads.
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$project_dir/.runtime/matplotlib"
export TMPDIR="$project_dir/.runtime/tmp"
mkdir -p "$MPLCONFIGDIR" "$TMPDIR"
research_python="${DOH_PYTHON:-}"
if [ -z "$research_python" ]; then
  if [ -x "$project_dir/.venv-research/bin/python" ]; then
    research_python="$project_dir/.venv-research/bin/python"
  else
    research_python="$(command -v python3)"
  fi
fi
research_probe='import sys; assert sys.version_info >= (3, 10), "Python >=3.10 required"; import numpy,pandas,pyarrow,sklearn'
if "$research_python" -c "$research_probe" >/dev/null 2>&1; then
  exec "$research_python" "$@"
fi
if [ "$(uname -s)" = Darwin ]; then
  # Universal Python can inherit x86_64 from a Rosetta/PyCharm terminal even
  # when its environment contains ARM64 extensions. Retry both explicit modes.
  for research_arch in arm64 x86_64; do
    if /usr/bin/arch "-$research_arch" "$research_python" -c "$research_probe" >/dev/null 2>&1; then
      printf 'Using %s Python: %s\n' "$research_arch" "$research_python" >&2
      exec /usr/bin/arch "-$research_arch" "$research_python" "$@"
    fi
  done
fi
printf '%s\n' 'No compatible numerical Python found. Set DOH_PYTHON to a Python >=3.10 with requirements.txt installed.' >&2
printf 'Selected Python: %s\n' "$research_python" >&2
# Show the actual native import/version error instead of hiding the cause.
"$research_python" -c "$research_probe" >&2 || true
exit 2
