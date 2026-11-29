"""清洗后(3xIQR)的品种级相关矩阵 + 异常值统计"""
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
    cols = {"荚数": c("单株荚数", "单株荚数"), "粒数": "粒数",
            "百粒重": c("百粒重g", "百粒重"), "单株粒重": c("单株粒重g", "单株粒重"),
            "株高": c("株高cm", "株高")}

    raw, clean, n_out = {}, {}, {}
    for n_, col in cols.items():
        v = pd.to_numeric(df[col], errors="coerce")
        q1, q3 = np.percentile(v.dropna(), [25, 75]); iqr = q3 - q1
        ok = (v >= q1 - 3*iqr) & (v <= q3 + 3*iqr)
        raw[n_] = v
        clean[n_] = v.where(ok)
        n_out[n_] = int((~ok & v.notna()).sum())

    m = df[["品种"]].copy()
    for n_ in cols:
        m[n_] = clean[n_]
    g = m.dropna(subset=["品种"]).groupby("品种")[list(cols)].mean().dropna()

    print(f"===== {label} (清洗后, n={len(g)}) =====")
    print(f"  剔除异常值数: {n_out}  (原始行数 {len(df)})")
    print(g.corr().round(3).to_string())
    print()
