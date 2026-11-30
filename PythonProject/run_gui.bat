@echo off
REM soygp 图形界面启动脚本 (Windows)
REM 先激活 conda 环境: conda activate soygp
cd /d %~dp0
streamlit run app.py --server.port 8501
pause
