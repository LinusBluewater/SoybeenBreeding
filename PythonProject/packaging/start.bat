@echo off
REM 启动 soygp 图形界面 (绿色包, 使用 .venv)
cd /d %~dp0

if not exist .venv (
    echo [错误] 尚未安装, 请先运行 install.bat
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat
set SOYGP_HOME=%cd%
streamlit run app.py --server.port 8501
pause
