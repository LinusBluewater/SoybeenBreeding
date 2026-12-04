"""PyInstaller 入口: 启动 Streamlit 图形界面 (可选的高级打包方式)

用法 (在 Windows 上构建单文件 exe, 需先 pip install pyinstaller):
    pyinstaller packaging/soygp.spec --noconfirm

产物: dist/soygp/soygp.exe (onedir) 或 dist/soygp.exe (onefile, 体积大启动慢)
"""
import os
import sys


def main():
    # PyInstaller 解压目录 (onefile) 或可执行文件目录 (onedir)
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    os.environ.setdefault("SOYGP_HOME", base)

    from streamlit.web import cli as stcli

    sys.argv = [
        "streamlit", "run", os.path.join(base, "app.py"),
        "--server.headless=true",
        "--global.developmentMode=false",
    ]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
