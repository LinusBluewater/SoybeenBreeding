#!/usr/bin/env bash
# soygp 安装脚本 (Linux / macOS)
# 创建独立虚拟环境并安装依赖, 不影响系统 Python
set -e
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
    echo "[错误] 未找到 python3, 请先安装 Python 3.10+"
    exit 1
fi

echo "[1/3] 创建虚拟环境 .venv ..."
"$PY" -m venv .venv

echo "[2/3] 安装依赖 (可能需要几分钟) ..."
. .venv/bin/activate
python -m pip install -U pip -q
pip install -r requirements.txt

echo "[3/3] 完成"
echo
echo "启动图形界面:  ./start.sh"
echo "命令行使用:    ./soygp.sh predict -i 新品种.vcf.gz"
