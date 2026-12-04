#!/usr/bin/env bash
# 启动 soygp 图形界面 (绿色包, 使用 .venv)
set -e
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
    echo "[错误] 尚未安装, 请先运行 ./install.sh"
    exit 1
fi

. .venv/bin/activate
export SOYGP_HOME="$(pwd)"
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:${LD_LIBRARY_PATH:-}"

PORT="${PORT:-8501}"
exec streamlit run app.py \
    --server.address 0.0.0.0 \
    --server.port "$PORT" \
    --server.headless true
