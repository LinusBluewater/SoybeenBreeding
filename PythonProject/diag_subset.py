"""关键诊断: AAF(有基因型)子集 vs 全群体 的数据一致性对比"""
import pandas as pd
import numpy as np

geno = pd.read_csv("data/geno_600.csv", index_col=0)
aaf_nums = set(geno.index.str.extract(r"AAF(\d+)-", expand=False).astype(int))

for fname, sheet, header, label in [
    ("PhysicData/2022潍坊农科院考种表-给计算机.xlsx", "840份大豆品种", 0, "2022"),
    ("PhysicData/2024年潍坊农科院考种-给计算机.xlsx", "山大栽培", 1, "2024"),
]:
    df = pd.read_excel(fname, sheet_name=sheet, header=header)
    idcol = df.columns[1] if header == 1 else "种植编号"
    df["品种"] = df[idcol].ffill().astype(str).str.extract(r"(\d+)", expand=False)
    c = lambda a, b: a if header == 0 else b
    cols = {"粒数": "粒数", "百粒重": c("百粒重g", "百粒重"),
            "单株粒重": c("单株粒重g", "单株粒重")}
    m = df[["品种"]].copy()
    for n, col in cols.items():
        m[n] = pd.to_numeric(df[col], errors="coerce")
    g = m.dropna(subset=["品种"]).groupby("品种")[list(cols)].mean()
    g.index = g.index.astype(int)
    g = g.dropna()
    g["推导"] = g["粒数"] * g["百粒重"] / 100

    for label2, sub in [("全群体", g), ("AAF子集", g[g.index.isin(aaf_nums)])]:
        if len(sub) < 10:
            continue
        r = np.corrcoef(sub["推导"], sub["单株粒重"])[0, 1]
        ratio = sub["单株粒重"].mean() / sub["推导"].mean()
        print(f"{label}-{label2}: n={len(sub)}, 推导vs实测 r={r:+.3f}, "
              f"实测/推导={ratio:.2f}")
    print()
