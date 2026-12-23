#!/bin/zsh
set -eu
cd "${0:A:h}"
export PYTHONDONTWRITEBYTECODE=1
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if [[ -x .venv/bin/python ]]; then
    PY=.venv/bin/python
else
    echo "首次安裝 Python 套件，需要網絡連線。"
    if command -v uv >/dev/null; then
        uv venv --python 3.12 .venv
        uv pip install --python .venv/bin/python -r requirements.txt
    else
        python3 -m venv .venv
        .venv/bin/python -m pip install -r requirements.txt
    fi
    PY=.venv/bin/python
fi
"$PY" experiment.py "$@"
