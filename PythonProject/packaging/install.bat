@echo off
REM soygp 安装脚本 (Windows)
REM 创建独立虚拟环境并安装依赖, 不影响系统 Python
cd /d %~dp0

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 python, 请先安装 Python 3.10+ 并勾选 Add to PATH
    pause
    exit /b 1
)

echo [1/3] 创建虚拟环境 .venv ...
python -m venv .venv
if errorlevel 1 goto :err

echo [2/3] 安装依赖 (可能需要几分钟) ...
call .venv\Scripts\activate.bat
python -m pip install -U pip -q
pip install -r requirements.txt
if errorlevel 1 goto :err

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
