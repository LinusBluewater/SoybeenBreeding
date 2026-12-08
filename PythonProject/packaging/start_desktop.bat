@echo off
REM 以桌面窗口方式启动 soygp (无需打开浏览器)
cd /d %~dp0

if not exist .venv (
    echo [错误] 尚未安装, 请先运行 install.bat
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat
set SOYGP_HOME=%cd%
python desktop.py
if errorlevel 1 pause
