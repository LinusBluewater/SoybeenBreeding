"""
测试: 用「粒数×百粒重/100」(推导单株粒重) 作为训练目标, 对比实测单株粒重

逻辑:
  实测单株粒重列与组分不相关(疑似测量口径问题), 但 粒数(r=0.60) 和 百粒重(r=0.80) 各自可预测
  -> 用它们的乘积作为目标, 可能得到更干净、更可预测的产量指标
"""
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.model_selection import KFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

SEED = 42
TRAITS = {
    "荚数": ("单株荚数", "单株荚数"),
    "粒数": ("粒数", "粒数"),
    "百粒重": ("百粒重g", "百粒重"),
    "单株粒重": ("单株粒重g", "单株粒重"),
}


def load_year(fname, sheet, header):
    df = pd.read_excel(fname, sheet_name=sheet, header=header)
    nums = df["种植编号"].ffill().astype(str).str.extract(r"(\d+)", expand=False)
    out = {}
    for trait, (c22, c24) in TRAITS.items():
        col = c22 if header == 0 else c24
        v = pd.to_numeric(df[col], errors="coerce")
        q1, q3 = np.percentile(v.dropna(), [25, 75]); iqr = q3 - q1
        mask = (v >= q1 - 3*iqr) & (v <= q3 + 3*iqr)
        sub = pd.DataFrame({"num": nums, "y": v}).loc[mask.values].dropna()
        sub["num"] = sub["num"].astype(int)
        out[trait] = sub.groupby("num")["y"].mean()
    return pd.DataFrame(out)


def main():
    p22 = load_year("PhysicData/2022潍坊农科院考种表-给计算机.xlsx", "840份大豆品种", 0)
    p24 = load_year("PhysicData/2024年潍坊农科院考种-给计算机.xlsx", "山大栽培", 1)
    common = sorted(set(p22.index) & set(p24.index))
    pheno = pd.DataFrame({t: (p22.loc[common, t] + p24.loc[common, t]) / 2 for t in TRAITS})

    geno = pd.read_csv("data/geno_600.csv", index_col=0)
    nums = geno.index.str.extract(r"AAF(\d+)-", expand=False).astype(int).values
    first = {}
    for i, n in enumerate(nums):
        first.setdefault(n, i)

    rows = [(n, first[n]) for n in pheno.index if n in first]
    idx = [r[1] for r in rows]
    valid = [r[0] for r in rows]
    X = geno.iloc[idx].values.astype(np.float32)
    X = SimpleImputer(strategy="most_frequent").fit_transform(X)
    X = StandardScaler().fit_transform(X)
    P = pheno.loc[valid].dropna(subset=list(TRAITS.keys()))
    keep = [i for i,n in enumerate(valid) if n in P.index]
    X = X[keep]
    print(f"样本 {len(valid)}, SNP {X.shape[1]}\n")

    kf = KFold(5, shuffle=True, random_state=SEED)

    def cv_r(y):
        oof = np.zeros(len(y))
        for tr, te in kf.split(X):
            m = Ridge(alpha=50000); m.fit(X[tr], y[tr])
            oof[te] = m.predict(X[te])
        return np.corrcoef(y, oof)[0, 1], oof

    print("=" * 60)
    print("各目标的可预测性 (5-fold CV r)")
    print("=" * 60)

    r_pod, _ = cv_r(P["荚数"].values)
    r_seed, oof_seed = cv_r(P["粒数"].values)
    r_sw, oof_sw = cv_r(P["百粒重"].values)
    r_real, _ = cv_r(P["单株粒重"].values)

    derived = (P["粒数"] * P["百粒重"] / 100).values
    r_derived, oof_derived = cv_r(derived)

    print(f"  荚数              r = {r_pod:.4f}")
    print(f"  粒数              r = {r_seed:.4f}")
    print(f"  百粒重            r = {r_sw:.4f}")
    print(f"  实测单株粒重      r = {r_real:.4f}   <- 当前使用的目标")
    print(f"  推导单株粒重      r = {r_derived:.4f}   <- 粒数×百粒重/100 作为目标")

    # 由两组分预测值相乘得到的 CV 预测
    oof_prod = oof_seed * oof_sw / 100
    r_prod = np.corrcoef(derived, oof_prod)[0, 1]
    print(f"\n  两模型乘积预测 (粒数模型×百粒重模型): r = {r_prod:.4f}")

    # 与实测单株粒重的关系
    print(f"\n  推导目标 vs 实测目标 相关: {np.corrcoef(derived, P['单株粒重'])[0,1]:+.3f}")


if __name__ == "__main__":
    main()
