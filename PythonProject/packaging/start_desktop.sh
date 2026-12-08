#!/usr/bin/env bash
# 以桌面窗口方式启动 soygp (无需打开浏览器)
# 需要图形环境 (本地桌面); 服务器无显示环境请使用 ./start.sh
set -e
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
    echo "[错误] 尚未安装, 请先运行 ./install.sh"
    exit 1
fi

. .venv/bin/activate
export SOYGP_HOME="$(pwd)"
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:${LD_LIBRARY_PATH:-}"

exec python desktop.py
