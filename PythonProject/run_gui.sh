#!/usr/bin/env bash
# soygp 图形界面启动脚本 (Linux / macOS)
#
# 用法:
#   ./run_gui.sh                 # 默认 8501 端口
#   PORT=8600 ./run_gui.sh       # 自定义端口
#
# 说明: 无论当前处于 base 还是其它 conda 环境, 都会自动激活 soygp 环境。
# 服务器上运行后, 本地浏览器访问 http://<服务器IP>:<端口>
# 或使用 SSH 隧道: ssh -L 8501:localhost:8501 myserver

set -e
cd "$(dirname "$0")"

# 1) 加载 conda 初始化脚本 (兼容常见安装路径)
# 注意: 交互 shell 里 conda 可能只是 condabin 下的可执行文件,
# 未初始化时 `conda activate` 会失败; 因此总是优先 source conda.sh
for CONDA_SH in \
    "$HOME/miniconda3/etc/profile.d/conda.sh" \
    "$HOME/anaconda3/etc/profile.d/conda.sh" \
    "/opt/conda/etc/profile.d/conda.sh"; do
    if [ -f "$CONDA_SH" ]; then
        # shellcheck disable=SC1090
        source "$CONDA_SH"
        break
    fi
done

# 2) 激活 soygp 环境 (当前在 base 时同样生效)
if command -v conda >/dev/null 2>&1; then
    conda activate soygp 2>/dev/null || true
fi

# 3) conda 环境内的 libstdc++ (避免系统库版本过低导致 sklearn 导入失败)
if [ -n "$CONDA_PREFIX" ]; then
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi

# 4) 确认 streamlit 可用
if ! command -v streamlit >/dev/null 2>&1; then
    echo "[错误] 未找到 streamlit。" >&2
    echo "        请先执行: conda activate soygp && pip install streamlit" >&2
    exit 1
fi

PORT="${PORT:-8501}"
exec streamlit run app.py \
    --server.address 0.0.0.0 \
    --server.port "$PORT" \
    --server.headless true
