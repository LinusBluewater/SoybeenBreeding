"""诊断2: 尝试 单株粒重 ≈ 荚数 × 粒数 × 百粒重/100 ?"""
import pandas as pd
import numpy as np

for fname, sheet, header, label in [
    ("PhysicData/2022潍坊农科院考种表-给计算机.xlsx", "840份大豆品种", 0, "2022"),
    ("PhysicData/2024年潍坊农科院考种-给计算机.xlsx", "山大栽培", 1, "2024"),
]:
    df = pd.read_excel(fname, sheet_name=sheet, header=header)
    c = lambda a, b: a if header == 0 else b
    pods = pd.to_numeric(df[c("单株荚数", "单株荚数")], errors="coerce")
    seeds = pd.to_numeric(df["粒数"], errors="coerce")
    sw = pd.to_numeric(df[c("百粒重g", "百粒重")], errors="coerce")
    pw = pd.to_numeric(df[c("单株粒重g", "单株粒重")], errors="coerce")

    d2 = pods * seeds * sw / 100
    ok = d2.notna() & pw.notna() & (d2 > 0)
    print(f"=== {label} ===")
    print(f"  荚数={pods.mean():.1f}, 粒数={seeds.mean():.1f}, 百粒重={sw.mean():.2f}, 单株粒重={pw.mean():.1f}")
    print(f"  荚数×粒数×百粒重/100 = {d2[ok].mean():.1f}")
    print(f"  比值 实测/推导 = {pw[ok].mean()/d2[ok].mean():.2f}")
    print(f"  相关 = {np.corrcoef(pw[ok], d2[ok])[0,1]:.3f}")
    # 单调性检查: 各列与单株粒重的相关
    for name, v in [("荚数", pods), ("粒数", seeds), ("百粒重", sw)]:
        m = v.notna() & pw.notna()
        print(f"  {name} vs 单株粒重: r={np.corrcoef(v[m], pw[m])[0,1]:+.3f}")
    print()
