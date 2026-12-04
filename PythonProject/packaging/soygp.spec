# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置 (可选的高级方式)

在项目根目录执行:
    pip install pyinstaller
    pyinstaller packaging/soygp.spec --noconfirm

产物: dist/soygp/  (onedir, 推荐: 启动快)
注意: Streamlit 打包体积较大 (300MB+), 首次启动较慢;
      若只需分发, 绿色版 zip (install.sh/bat) 通常更简单可靠。
"""
import os

ROOT = os.path.abspath(os.getcwd())
OUT = os.path.join(ROOT, "dist", "soygp")

datas = [
    (os.path.join(ROOT, "app.py"), "."),
    (os.path.join(ROOT, "outputs"), "outputs"),
    (os.path.join(ROOT, "PhysicData"), "PhysicData"),
]

hiddenimports = [
    "soygp", "soygp.cli", "soygp.config", "soygp.genotype",
    "soygp.phenotype", "soygp.blup", "soygp.modeling",
    "soygp.predicting", "soygp.breeding", "soygp.gwas",
]

from PyInstaller.utils.hooks import collect_all
for pkg in ("streamlit", "sklearn", "statsmodels", "pandas", "scipy"):
    d, b, h = collect_all(pkg)
    datas += d
    hiddenimports += h

a = Analysis(
    [os.path.join(ROOT, "packaging", "soygp_launcher.py")],
    pathex=[ROOT],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["tensorflow", "keras", "torch", "matplotlib"],
    noarchive=False,
)

pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="soygp",
    console=True,
)
coll = COLLECT(exe, a.binaries, a.datas, name="soygp")
