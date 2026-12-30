"""表型读取与清洗: 考种表 -> 品种级多年均值 (支持年份间标准化)"""
import re
import numpy as np
import pandas as pd


def iqr_mask(vals, k=3.0):
    """k×IQR 异常值掩码 (布尔)"""
    q1, q3 = np.percentile(vals.dropna(), [25, 75])
    iqr = q3 - q1
    return (vals >= q1 - k * iqr) & (vals <= q3 + k * iqr) & vals.notna()


def load_pin_map(path):
    """读取 品系 -> AAF 数字编号 的映射表 (如 2023潍坊农科院对应.xlsx)

    Sheet1 两列: 品系, 测序编号 (如 AAF0001-W / L1)
    只保留 AAF 结尾的编号 (与基因型样本对应的部分)
    """
    df = pd.read_excel(path, sheet_name="Sheet1")
    df.columns = ["品系", "测序编号"]
    df["品系"] = pd.to_numeric(df["品系"], errors="coerce")
    out = {}
    for pin, code in zip(df["品系"], df["测序编号"]):
        if pd.isna(pin):
            continue
        m = re.match(r"AAF(\d+)-", str(code))
        if m:
            out[int(pin)] = int(m.group(1))
    return out


def load_year_means(fname, sheet, header, id_col, col_map,
                    pin_map=None, verbose=True):
    """读一年考种表: IQR 清洗 -> 每品种 5 株均值

    pin_map: 可选 dict {品系号: 品种数字编号}. 提供时按映射表转换编号
             (用于 2023 这类用"品系"编号的年份)
    """
    df = pd.read_excel(fname, sheet_name=sheet, header=header)
    if id_col not in df.columns:
        id_col = df.columns[1]
    raw = df[id_col].ffill()

    if pin_map is not None:
        pin = pd.to_numeric(raw, errors="coerce")
        nums = pin.astype("Int64").map(pin_map)
    else:
        nums = raw.astype(str).str.extract(r"(\d+)", expand=False)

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


def load_multi_year(sources, traits=None, min_years=2, normalize=True,
                    verbose=True):
    """读取多年考种表, 按年标准化后取均值

    参数
    ----
    sources : list
        每项为 (文件, sheet, header, id列, 性状->列名[, 品系映射文件])
    min_years : int
        品种至少有几个年份的数据才纳入
    normalize : bool
        是否按年 z-score 标准化到首年分布 (各年量纲不同时必需)

    返回: DataFrame[品种数字, 性状...] (保留原量纲; 缺失为 NaN)
    """
    yearly = []
    for src in sources:
        fname, sheet, header, id_col, col_map = src[:5]
        map_file = src[5] if len(src) > 5 else None
        pin_map = load_pin_map(map_file) if map_file else None
        yearly.append(load_year_means(fname, sheet, header, id_col, col_map,
                                      pin_map=pin_map, verbose=verbose))
    if not yearly:
        raise ValueError("sources 不能为空")

    ref = yearly[0]          # 参照年: 沿用其均值/标准差作为量纲基准
    trait_names = traits or list(ref.columns)

    years_norm = []
    for y in yearly:
        yn = pd.DataFrame(index=y.index)
        for t in trait_names:
            if t not in y.columns:
                continue
            s = y[t].dropna()
            if normalize and t in ref.columns and s.std() > 0:
                mu_ref, sd_ref = ref[t].mean(), ref[t].std()
                yn[t] = (s - s.mean()) / s.std() * sd_ref + mu_ref
            else:
                yn[t] = s
        years_norm.append(yn)

    union = sorted(set().union(*[set(y.index) for y in years_norm]))
    out = {}
    for t in trait_names:
        cols = [y[t] for y in years_norm if t in y.columns]
        if not cols:
            continue
        df = pd.concat(cols, axis=1)
        cnt = df.notna().sum(axis=1)
        mean = df.mean(axis=1)
        mean[cnt < min_years] = np.nan
        out[t] = mean.reindex(union)

    res = pd.DataFrame(out)
    res = res.dropna(how="all")
    if verbose:
        print(f"  多年合并: {len(res)} 个品种 (至少 {min_years} 年数据)"
              f"{' (按年标准化)' if normalize else ''}")
    return res
