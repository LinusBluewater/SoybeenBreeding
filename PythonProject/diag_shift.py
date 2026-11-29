"""决定性诊断: 单株粒重列是否与其他列存在行/品种错位

测试:
  1. 原始相关
  2. 平移 k 个品种后相关 (若某 k 处相关突增 -> 行错位)
  3. 反转后相关
  4. 单调性检查 (列是否被排序过)
"""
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
        "粒数": "粒数",
        "百粒重": c("百粒重g", "百粒重"),
        "单株粒重": c("单株粒重g", "单株粒重"),
        "荚数": c("单株荚数", "单株荚数"),
    }
    m = df[["品种"]].copy()
    for name, col in cols.items():
        m[name] = pd.to_numeric(df[col], errors="coerce")
    g = m.dropna(subset=["品种"]).groupby("品种")[list(cols.keys())].mean()
    g = g.dropna(subset=["粒数", "百粒重", "单株粒重"])
    g["推导"] = g["粒数"] * g["百粒重"] / 100

    print(f"===== {label} (品种级 n={len(g)}) =====")
    base = np.corrcoef(g["推导"], g["单株粒重"])[0, 1]
    print(f"  原始相关(推导 vs 实测): {base:+.3f}")

    # 平移测试
    print("  平移测试 (k=品种数偏移):")
    best = (0, abs(base))
    for k in range(-5, 6):
        if k == 0:
            continue
        a = g["推导"].values
        b = g["单株粒重"].values
        if k > 0:
            aa, bb = a[:-k], b[k:]
        else:
            aa, bb = a[-k:], b[:k]
        r = np.corrcoef(aa, bb)[0, 1]
        flag = " <== 异常" if abs(r) > 0.3 else ""
        print(f"    k={k:+d}: r={r:+.3f}{flag}")
        if abs(r) > best[1]:
            best = (k, abs(r))

    # 反转
    r_rev = np.corrcoef(g["推导"].values, g["单株粒重"].values[::-1])[0, 1]
    print(f"  反转相关: {r_rev:+.3f}")

    # 单调性: 单株粒重沿品种顺序是否被排序
    vals = g["单株粒重"].dropna().values
    diffs = np.diff(vals)
    frac_up = (diffs > 0).mean()
    print(f"  单株粒重沿行顺序: 上升比例={frac_up:.2f} (0.5=随机, 1.0=升序)")

    # 与其他性状的最大相关
    print("  单株粒重 与各性状相关:", end=" ")
    for col in ["粒数", "百粒重", "荚数", "推导"]:
        r = np.corrcoef(g[col], g["单株粒重"])[0, 1]
        print(f"{col}={r:+.3f}", end="  ")
    print()

    # 参考: 荚数×粒数, 是否等于某列
    print(f"  粒数/荚数 = {(g['粒数']/g['荚数']).mean():.2f}")
    print()
