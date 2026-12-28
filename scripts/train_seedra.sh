#!/usr/bin/env bash
set -euo pipefail

# Verify repository root and active shared virtual environment.
if [[ ! -f "configs/study.yaml" || ! -f "scripts/train.py" ]]; then
  echo "ERROR: run scripts/train_seedra.sh from the SEEDRA repository root." >&2
  exit 2
fi
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  echo "ERROR: activate the shared virtual environment (.venv) before running." >&2
  exit 2
fi

export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${XDG_CACHE_HOME:-$HOME/.cache}/seedra/matplotlib"

# Verify package path and standard profiler import safety before importing Torch.
python -I -c 'from pathlib import Path; import seedra; assert Path(seedra.__file__).resolve() == Path("src/__init__.py").resolve()' >/dev/null
(cd scripts && python -c 'import cProfile, profile; assert profile.Profile and cProfile.Profile') >/dev/null

exec python scripts/train.py --rgb-campaign "$@"
