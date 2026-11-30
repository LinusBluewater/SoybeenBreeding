#!/usr/bin/env bash
# soygp 图形界面启动脚本 (Linux / macOS)
#
# 用法:
#   ./run_gui.sh                 # 默认 8501 端口
#   PORT=8600 ./run_gui.sh       # 自定义端口
#
# 服务器上运行后, 本地浏览器访问 http://<服务器IP>:<端口>
# 或使用 SSH 隧道: ssh -L 8501:localhost:8501 myserver

set -e
cd "$(dirname "$0")"

# 尝试激活 conda 环境 (若未激活)
if [ -z "$CONDA_PREFIX" ] && command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate soygp
fi

# conda 环境内的 libstdc++ (避免系统库版本过低)
if [ -n "$CONDA_PREFIX" ]; then
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi

PORT="${PORT:-8501}"
exec streamlit run app.py \
    --server.address 0.0.0.0 \
    --server.port "$PORT" \
    --server.headless true
