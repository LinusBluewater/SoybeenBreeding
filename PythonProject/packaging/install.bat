@echo off
REM soygp 安装脚本 (Windows)
REM 创建独立虚拟环境并安装依赖, 不影响系统 Python
setlocal
cd /d %~dp0

REM ---- 1. 选择 Python >= 3.10 ----
set "PY=python"
%PY% -c "import sys; raise SystemExit(0 if sys.version_info>=(3,10) else 1)" >nul 2>nul
if errorlevel 1 (
    py -3 -c "import sys; raise SystemExit(0 if sys.version_info>=(3,10) else 1)" >nul 2>nul
    if not errorlevel 1 (
        set "PY=py -3"
    ) else (
        echo [错误] 未找到 Python 3.10+
        echo        请安装 Python 3.10 或更高版本, 安装时勾选 "Add Python to PATH"
        pause
        exit /b 1
    )
)

echo [1/3] 创建虚拟环境 .venv ...
%PY% -m venv .venv
if errorlevel 1 goto :err

echo [2/3] 安装依赖 (可能需要几分钟) ...
call .venv\Scripts\activate.bat
python -m pip install -U pip -q
pip install -r requirements.txt
if errorlevel 1 goto :err

REM 可选: 桌面窗口组件
echo [2.5/3] 安装桌面窗口组件 (可选) ...
pip install pywebview >nul 2>nul
if errorlevel 1 (
    echo       [提示] pywebview 安装失败, 将使用浏览器模式 start.bat
) else (
    echo       桌面窗口可用: start_desktop.bat
)

echo [3/3] 完成
echo.
echo 启动图形界面:  start.bat
echo 命令行使用:    soygp.bat predict -i 新品种.vcf.gz
pause
exit /b 0

:err
echo [错误] 安装失败, 请检查网络或 Python 版本
pause
exit /b 1
