#!/usr/bin/env bash
# soygp 安装脚本 (Linux / macOS)
# 创建独立虚拟环境并安装依赖, 不影响系统 Python
set -e
cd "$(dirname "$0")"

# ---- 1. 选择合适的 Python (>= 3.10) ----
pick_python() {
    for cand in "$1" python3.13 python3.12 python3.11 python3.10 python3; do
        if command -v "$cand" >/dev/null 2>&1; then
            if "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
                echo "$cand"
                return 0
            fi
        fi
    done
    return 1
}

PY=$(pick_python "${PYTHON:-python3}") || {
    echo "[错误] 未找到 Python 3.10+"
    echo "        当前 python3 版本: $(python3 --version 2>&1)"
    echo "        请安装 Python 3.10 或更高版本后重试, 或指定: PYTHON=/path/to/python3.11 ./install.sh"
    exit 1
}
echo "使用 Python: $($PY --version)  ($(command -v "$PY"))"

# ---- 2. 创建虚拟环境 ----
echo "[1/3] 创建虚拟环境 .venv ..."
"$PY" -m venv .venv

# ---- 3. 安装依赖 ----
echo "[2/3] 安装依赖 (可能需要几分钟) ..."
. .venv/bin/activate
python -m pip install -U pip -q
pip install -r requirements.txt

# 可选: 桌面窗口组件 (失败不影响使用, 会自动回退浏览器)
echo "[2.5/3] 安装桌面窗口组件 (可选) ..."
if pip install pywebview >/dev/null 2>&1; then
    echo "      桌面窗口可用: ./start_desktop.sh"
else
    echo "      [提示] pywebview 安装失败, 将使用浏览器模式 (./start.sh)"
fi

# 旧系统 glibc 检查: sklearn 需要较新的 libstdc++
if ! python -c "import sklearn" 2>/dev/null; then
    echo "[警告] sklearn 导入失败 (通常是系统 libstdc++ 过旧)。"
    echo "        若系统有 conda, 用 conda 的 python 安装可能更稳妥:"
    echo "        PYTHON=\$CONDA_PREFIX/bin/python ./install.sh"
fi

echo "[3/3] 完成"
echo
echo "启动图形界面:  ./start.sh"
echo "命令行使用:    ./soygp.sh predict -i 新品种.vcf.gz"
