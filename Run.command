#!/bin/zsh
set -e
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
if [[ -x .venv/bin/python ]]; then
    python_bin=.venv/bin/python
elif [[ -x /opt/anaconda3/bin/python ]]; then
    python_bin=/opt/anaconda3/bin/python
else
    python_bin=python3
fi
port=8572
echo "Dashboard at http://127.0.0.1:$port  •  Press Control-C to stop."
exec "$python_bin" -m streamlit run app.py --server.port="$port" --server.headless=false
