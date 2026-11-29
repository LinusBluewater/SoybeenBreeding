"""诊断3: 品种级均值的性状间相关 (排除行对齐问题)"""
import pandas as pd
import numpy as np

for fname, sheet, header, label in [
    ("PhysicData/2022潍坊农科院考种表-给计算机.xlsx", "840份大豆品种", 0, "2022"),
    ("PhysicData/2024年潍坊农科院考种-给计算机.xlsx", "山大栽培", 1, "2024"),
]:
    df = pd.read_excel(fname, sheet_name=sheet, header=header)
    idcol = df.columns[1] if header == 1 else "种植编号"
    df["品种"] = df[idcol].ffill().astype(str).str.extract(r"(\d+)", expand=False)
    c = lambda a, b: a if header == 0 else b
    cols = {
        "荚数": c("单株荚数", "单株荚数"),
        "粒数": "粒数",
        "百粒重": c("百粒重g", "百粒重"),
        "单株粒重": c("单株粒重g", "单株粒重"),
        "株高": c("株高cm", "株高"),
    }
    m = df[["品种"] + list(cols.values())].copy()
    for name, col in cols.items():
        m[name] = pd.to_numeric(m[col], errors="coerce")
    g = m.dropna(subset=["品种"]).groupby("品种")[list(cols.keys())].mean().dropna()

    print(f"=== {label} 品种级 (n={len(g)}) ===")
    print("  性状间相关矩阵:")
    print(g.corr().round(3).to_string())
    print()
