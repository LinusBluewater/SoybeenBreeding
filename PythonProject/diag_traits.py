"""诊断: 单株粒重 与 粒数×百粒重/100 的关系 (分年份)"""
import pandas as pd
import numpy as np

for fname, sheet, header, label in [
    ("PhysicData/2022潍坊农科院考种表-给计算机.xlsx", "840份大豆品种", 0, "2022"),
    ("PhysicData/2024年潍坊农科院考种-给计算机.xlsx", "山大栽培", 1, "2024"),
]:
    df = pd.read_excel(fname, sheet_name=sheet, header=header)
    cols = {
        "粒数": "粒数",
        "百粒重": "百粒重g" if header == 0 else "百粒重",
        "单株粒重": "单株粒重g" if header == 0 else "单株粒重",
        "荚数": "单株荚数",
    }
    d = {k: pd.to_numeric(df[v], errors="coerce") for k, v in cols.items()}
    derived = d["粒数"] * d["百粒重"] / 100
    ok = derived.notna() & d["单株粒重"].notna()
    print(f"=== {label} ===")
    print(f"  粒数均值={d['粒数'].mean():.1f}, 百粒重={d['百粒重'].mean():.2f}, "
          f"单株粒重={d['单株粒重'].mean():.1f}")
    print(f"  推导(粒数×百粒重/100)均值={derived.mean():.1f}")
    print(f"  比值 实测/推导 = {d['单株粒重'].mean()/derived.mean():.2f}")
    print(f"  相关: {np.corrcoef(d['单株粒重'][ok], derived[ok])[0,1]:.3f}")
    print(f"  粒数/荚数 = {(d['粒数']/d['荚数']).mean():.2f}  (每荚粒数?)")
    print()
