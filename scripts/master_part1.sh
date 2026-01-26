#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PROJECT_DIR="${PROJECT_DIR:-${PROJECT_ROOT}/project}"
VENV_DIR="${VENV_DIR:-${PROJECT_ROOT}/.venv-part1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "${PROJECT_DIR}/structures" "${PROJECT_DIR}/logs"

if [[ ! -d "${VENV_DIR}" ]]; then
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

pip install --upgrade pip setuptools wheel
pip install "biopython>=1.83" "numpy>=1.26" "requests>=2.31" "pdb2pqr>=3.6"

LOG_DIR="${PROJECT_DIR}/logs"
mkdir -p "${LOG_DIR}"

python "${PROJECT_ROOT}/scripts/prepare_structures.py" \
  --project-dir "${PROJECT_DIR}" \
  | tee "${LOG_DIR}/part1_prepare.log"

printf '\nPart 1 complete. Prepared files are in %s\n' "${PROJECT_DIR}/structures/prepared"
