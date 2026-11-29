"""
逐品种核对: 单株粒重 = 粒数 × 百粒重 / 100 ?
分年份 / 分批次(AAF vs 非AAF), 含异常值清洗与回归斜率
"""
import pandas as pd
import numpy as np

geno = pd.read_csv("data/geno_600.csv", index_col=0)
aaf = set(geno.index.str.extract(r"AAF(\d+)-", expand=False).astype(int))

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

    def iqr_clean(s):
        v = pd.to_numeric(s, errors="coerce")
        q1, q3 = np.percentile(v.dropna(), [25, 75]); iqr = q3 - q1
        return v.where((v >= q1 - 3*iqr) & (v <= q3 + 3*iqr))

    m = df[["品种"]].copy()
    for n_, col in cols.items():
        m[n_] = iqr_clean(df[col])
    g = m.dropna(subset=["品种"]).groupby("品种")[list(cols)].mean().dropna()
    g.index = g.index.astype(int)
    g["推导"] = g["粒数"] * g["百粒重"] / 100
    g = g[g["推导"] > 0]

    for tag, sub in [("全群体", g), ("AAF子集", g[g.index.isin(aaf)])]:
        if len(sub) < 20:
            continue
        r = np.corrcoef(sub["推导"], sub["单株粒重"])[0, 1]
        # 回归斜率: 实测 = a×推导 + b
        a, b = np.polyfit(sub["推导"], sub["单株粒重"], 1)
        ratio = sub["单株粒重"].mean() / sub["推导"].mean()
        # 若按比例换算后的相对误差
        rel = ((sub["单株粒重"] / a) - sub["推导"]).abs() / sub["推导"]
        print(f"{label}-{tag} (n={len(sub)}):")
        print(f"  均值: 粒数={sub['粒数'].mean():.1f}, 百粒重={sub['百粒重'].mean():.2f}, "
              f"推导={sub['推导'].mean():.1f}g, 实测={sub['单株粒重'].mean():.1f}g")
        print(f"  相关 r={r:+.3f} | 回归斜率 a={a:.2f} | 均值比={ratio:.2f} "
              f"| 按斜率折算后中位相对误差={np.median(rel)*100:.0f}%")
        print()

    if label == "2024":
        sub = g[g.index.isin(aaf)]
        print("  【2024 AAF 逐品种示例】")
        show = sub.head(8)[["粒数", "百粒重", "推导", "单株粒重"]].copy()
        show["实测/推导"] = (show["单株粒重"] / show["推导"]).round(2)
        print(show.round(2).to_string())
        print()
