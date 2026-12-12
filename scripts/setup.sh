#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON_BIN:-python3.12}"
env_dir=".venv-ai4be"

"$python_bin" -c 'import sys; sys.exit("Python 3.12 is required" if sys.version_info[:2] != (3, 12) else 0)'
if [[ ! -x "$env_dir/bin/python" ]]; then
    "$python_bin" -m venv "$env_dir"
fi
"$env_dir/bin/python" -m ensurepip --upgrade
"$env_dir/bin/python" -m pip install --disable-pip-version-check --retries 1 -e .
"$env_dir/bin/python" -m pip check
"$env_dir/bin/python" -c 'import docx, m5py, matplotlib, mealpy, numpy, optuna, pandas, scipy, sklearn; print("AI4BE environment ready")'
