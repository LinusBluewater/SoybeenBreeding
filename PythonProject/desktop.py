"""soygp 桌面窗口启动器: 以内置窗口运行图形界面, 无需打开浏览器

用法:
    python desktop.py                 # 打开原生窗口 (需 pywebview)
    python desktop.py --browser       # 强制使用系统浏览器
    SOYGP_SELFTEST=1 python desktop.py  # 无界面自检 (用于自动化测试)

说明:
    后台启动 Streamlit 服务 (仅监听 127.0.0.1), 然后用 pywebview 创建窗口。
    未安装 pywebview 或窗口创建失败时, 自动回退到系统浏览器。
"""
import os
import sys
import time
import socket
import threading
import subprocess
import urllib.request
import webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__))
START_PORT = int(os.environ.get("PORT", 8501))


def free_port(start):
    for p in range(start, start + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    raise RuntimeError("未找到可用端口")


def has_display():
    """判断是否有图形环境 (无显示的服务器上不创建窗口)"""
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def serve_and_wait(port, proc):
    """不打开窗口, 保持服务运行 (供远程浏览器/SSH 隧道访问)"""
    print(f"[soygp] 服务运行中: http://127.0.0.1:{port}")
    print("[soygp] 可用浏览器访问, 或 Ctrl+C 退出")
    try:
        proc.wait()
    except KeyboardInterrupt:
        pass
    return 0


def wait_health(port, proc, timeout=120):
    url = f"http://127.0.0.1:{port}/_stcore/health"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False          # 子进程已退出
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.4)
    return False


def main():
    force_browser = "--browser" in sys.argv
    selftest = os.environ.get("SOYGP_SELFTEST") == "1"

    port = free_port(START_PORT)
    env = dict(os.environ)
    env.setdefault("SOYGP_HOME", ROOT)

    cmd = [
        sys.executable, "-m", "streamlit", "run",
        os.path.join(ROOT, "app.py"),
        "--server.headless=true",
        "--server.address", "127.0.0.1",
        "--server.port", str(port),
        "--browser.gatherUsageStats=false",
        "--global.developmentMode=false",
    ]
    print(f"[soygp] 启动服务 (端口 {port}) ...")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env)

    try:
        if not wait_health(port, proc):
            print("[错误] 服务启动失败或超时")
            return 1
        print(f"[soygp] 服务就绪: http://127.0.0.1:{port}")

        if selftest:
            print("[selftest] OK")
            return 0

        if force_browser:
            opened = webbrowser.open(f"http://127.0.0.1:{port}")
            if not opened:
                return serve_and_wait(port, proc)
            print("[soygp] 已在浏览器打开; 关闭本窗口或按 Ctrl+C 退出")
            proc.wait()
            return 0

        # 无图形环境 (如服务器) 时不尝试创建窗口, 避免挂起
        if not has_display():
            print("[提示] 未检测到图形环境, 不打开桌面窗口")
            return serve_and_wait(port, proc)

        # 尝试原生窗口
        try:
            import webview  # pywebview
        except Exception as e:
            print(f"[提示] 未安装 pywebview ({e})")
            print("[soygp] 回退到浏览器模式")
            opened = webbrowser.open(f"http://127.0.0.1:{port}")
            if not opened:
                return serve_and_wait(port, proc)
            proc.wait()
            return 0

        try:
            webview.create_window(
                "soygp  大豆基因组育种辅助系统",
                f"http://127.0.0.1:{port}",
                width=1400, height=900,
                min_size=(1024, 700),
            )
            print("[soygp] 已打开桌面窗口 (关闭窗口即退出)")
            webview.start()
        except Exception as e:
            print(f"[提示] 桌面窗口创建失败 ({e})")
            print("[soygp] 回退到浏览器模式")
            opened = webbrowser.open(f"http://127.0.0.1:{port}")
            if not opened:
                return serve_and_wait(port, proc)
            proc.wait()
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main())
