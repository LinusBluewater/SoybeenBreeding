"""表型读取与清洗: 考种表 -> 品种级多年均值"""
import numpy as np
import pandas as pd


def iqr_mask(vals, k=3.0):
    """k×IQR 异常值掩码 (布尔)"""
    q1, q3 = np.percentile(vals.dropna(), [25, 75])
    iqr = q3 - q1
    return (vals >= q1 - k * iqr) & (vals <= q3 + k * iqr) & vals.notna()


def load_year_means(fname, sheet, header, id_col, col_map, verbose=True):
    """读一年考种表: IQR 清洗 -> 每品种 5 株均值"""
    df = pd.read_excel(fname, sheet_name=sheet, header=header)
    if id_col not in df.columns:
        id_col = df.columns[1]
    nums = df[id_col].ffill().astype(str).str.extract(r"(\d+)", expand=False)

    result, removed = {}, {}
    for trait, col in col_map.items():
        if col not in df.columns:
            continue
        v = pd.to_numeric(df[col], errors="coerce")
        mask = iqr_mask(v)
        removed[trait] = int((~mask & v.notna()).sum())
        sub = pd.DataFrame({"num": nums, "y": v}).loc[mask.values].dropna()
        sub["num"] = sub["num"].astype(int)
        result[trait] = sub.groupby("num")["y"].mean()

    if verbose and removed:
        print(f"  {fname.split('/')[-1]}: 剔除异常值 {removed}")
    return pd.DataFrame(result)


def load_multi_year(sources, traits=None, verbose=True):
    """读取多年考种表并求均值

    sources: [(文件, sheet, header, id列, 性状->列名), ...]
    返回: DataFrame[品种数字, 性状...]
    """
    yearly = []
    for fname, sheet, header, id_col, col_map in sources:
        yearly.append(load_year_means(fname, sheet, header, id_col, col_map,
                                      verbose=verbose))
    common = set(yearly[0].index)
    for y in yearly[1:]:
        common &= set(y.index)
    common = sorted(common)
    if verbose:
        print(f"  多年交集: {len(common)} 个品种")

    out = {}
    for t in (traits or yearly[0].columns):
        cols = [y[t] for y in yearly if t in y.columns]
        if cols:
            out[t] = sum(c.loc[common] for c in cols) / len(cols)
    return pd.DataFrame(out)
