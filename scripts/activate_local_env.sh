#!/usr/bin/env bash
# Configure all Python, ML, Jupyter, and pip caches/temp directories inside the project folder.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE_DIR="${PROJECT_ROOT}/.cache"
TEMP_DIR="${PROJECT_ROOT}/.tmp"

mkdir -p \
  "${CACHE_DIR}/pip" \
  "${CACHE_DIR}/matplotlib" \
  "${CACHE_DIR}/torch" \
  "${CACHE_DIR}/torchinductor" \
  "${CACHE_DIR}/ruff" \
  "${CACHE_DIR}/pytest" \
  "${CACHE_DIR}/ipython" \
  "${CACHE_DIR}/jupyter/data" \
  "${CACHE_DIR}/jupyter/config" \
  "${TEMP_DIR}/joblib" \
  "${TEMP_DIR}/jupyter"

export PYTHONPATH="${PROJECT_ROOT}/src"
export TMP="${TEMP_DIR}"
export TEMP="${TEMP_DIR}"
export TMPDIR="${TEMP_DIR}"
export XDG_CACHE_HOME="${CACHE_DIR}"
export PIP_CONFIG_FILE="${PROJECT_ROOT}/.pip/pip.ini"
export PIP_CACHE_DIR="${CACHE_DIR}/pip"
export MPLCONFIGDIR="${CACHE_DIR}/matplotlib"
export TORCH_HOME="${CACHE_DIR}/torch"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_DIR}/torchinductor"
export JOBLIB_TEMP_FOLDER="${TEMP_DIR}/joblib"
export RUFF_CACHE_DIR="${CACHE_DIR}/ruff"
export IPYTHONDIR="${CACHE_DIR}/ipython"
export JUPYTER_DATA_DIR="${CACHE_DIR}/jupyter/data"
export JUPYTER_CONFIG_DIR="${CACHE_DIR}/jupyter/config"
export JUPYTER_RUNTIME_DIR="${TEMP_DIR}/jupyter"

if [[ -f "${PROJECT_ROOT}/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/.venv/bin/activate"
fi

echo "Configured project-local environment inside: ${PROJECT_ROOT}"
