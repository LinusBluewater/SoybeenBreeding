@echo off
REM soygp 命令行入口 (绿色包, 使用 .venv)
cd /d %~dp0

if not exist .venv (
    echo [错误] 尚未安装, 请先运行 install.bat
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat
set SOYGP_HOME=%cd%
python -m soygp %*
pause
