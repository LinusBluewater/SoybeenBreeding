"""
测试: 用组分性状(粒数×百粒重)预测单株粒重, 对比直接建模

原理: 单株粒重 ≈ 粒数 × 百粒重 / 100  (确定性组分关系)
若组分预测更准, 则组合预测可能优于直接预测

实验:
  A. 直接: Ridge(基因型) -> 单株粒重
  B. 推导: Ridge(基因型) -> 粒数, 百粒重, 相乘除以100
  C. 堆叠: 用预测的组分+基因型特征, 二级模型 -> 单株粒重
"""
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.model_selection import KFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

TRAITS_MAP = {
    "荚数": ("单株荚数", "单株荚数"),
    "粒数": ("粒数", "粒数"),
    "百粒重": ("百粒重g", "百粒重"),
    "单株粒重": ("单株粒重g", "单株粒重"),
}
SEED = 42


def load_year(fname, sheet, header):
    df = pd.read_excel(fname, sheet_name=sheet, header=header)
    nums = df["种植编号"].ffill().astype(str).str.extract(r"(\d+)", expand=False)
    out = {}
    for trait, (c22, c24) in TRAITS_MAP.items():
        col = c22 if header == 0 else c24
        v = pd.to_numeric(df[col], errors="coerce")
        q1, q3 = np.percentile(v.dropna(), [25, 75]); iqr = q3 - q1
        mask = (v >= q1 - 3*iqr) & (v <= q3 + 3*iqr)
        sub = pd.DataFrame({"num": nums, "y": v}).loc[mask.values].dropna()
        sub["num"] = sub["num"].astype(int)
        out[trait] = sub.groupby("num")["y"].mean()
    return pd.DataFrame(out)


def main():
    pheno22 = load_year("PhysicData/2022潍坊农科院考种表-给计算机.xlsx", "840份大豆品种", 0)
    pheno24 = load_year("PhysicData/2024年潍坊农科院考种-给计算机.xlsx", "山大栽培", 1)
    common = sorted(set(pheno22.index) & set(pheno24.index))
    pheno = pd.DataFrame({t: (pheno22.loc[common, t] + pheno24.loc[common, t]) / 2
                          for t in TRAITS_MAP})

    geno = pd.read_csv("data/geno_600.csv", index_col=0)
    nums = geno.index.str.extract(r"AAF(\d+)-", expand=False).astype(int).values
    first = {}
    for i, n in enumerate(nums):
        first.setdefault(n, i)

    idx = [first[n] for n in pheno.index if n in first]
    valid = [n for n in pheno.index if n in first]
    X = geno.iloc[idx].values.astype(np.float32)
    X = SimpleImputer(strategy="most_frequent").fit_transform(X)
    X = StandardScaler().fit_transform(X)
    P = pheno.loc[valid]
    print(f"样本: {len(valid)}, SNP: {X.shape[1]}")

    # 组分关系验证
    derived = P["粒数"] * P["百粒重"] / 100
    r_exact = np.corrcoef(P["单株粒重"], derived)[0, 1]
    print(f"组分恒等式 粒数×百粒重/100 与单株粒重的相关: {r_exact:.3f}")
    print(f"  均值: 推导 {derived.mean():.1f} vs 实测 {P['单株粒重'].mean():.1f}\n")

    kf = KFold(5, shuffle=True, random_state=SEED)

    def cv_pred(y):
        """5-fold OOF 预测"""
        oof = np.zeros(len(y))
        for tr, te in kf.split(X):
            m = Ridge(alpha=50000); m.fit(X[tr], y[tr])
            oof[te] = m.predict(X[te])
        return oof

    y_dz = P["单株粒重"].values
    y_ls = P["粒数"].values
    y_sw = P["百粒重"].values

    # A. 直接
    oof_direct = cv_pred(y_dz)
    r_direct = np.corrcoef(y_dz, oof_direct)[0, 1]

    # B. 组分推导
    oof_ls, oof_sw = cv_pred(y_ls), cv_pred(y_sw)
    oof_derived = oof_ls * oof_sw / 100
    r_derived = np.corrcoef(y_dz, oof_derived)[0, 1]

    # C. 堆叠: 组分预测值 + 基因型 -> 二级模型
    oof_stack = np.zeros(len(y_dz))
    for tr, te in kf.split(X):
        X_aug = np.column_stack([X, oof_ls, oof_sw])
        m = Ridge(alpha=50000); m.fit(X_aug[tr], y_dz[tr])
        oof_stack[te] = m.predict(X_aug[te])
    r_stack = np.corrcoef(y_dz, oof_stack)[0, 1]

    # D. 仅用组分(不含基因型)的二级线性模型
    oof_stack2 = np.zeros(len(y_dz))
    for tr, te in kf.split(X):
        X_aug = np.column_stack([oof_ls, oof_sw, oof_ls * oof_sw / 100])
        m = Ridge(alpha=1.0); m.fit(X_aug[tr], y_dz[tr])
        oof_stack2[te] = m.predict(X_aug[te])
    r_stack2 = np.corrcoef(y_dz, oof_stack2)[0, 1]

    print("=" * 55)
    print("单株粒重预测: 直接 vs 组分法")
    print("=" * 55)
    print(f"  A. 直接建模 (基因型->单株粒重):        r = {r_direct:.4f}")
    print(f"  B. 组分推导 (粒数×百粒重/100):          r = {r_derived:.4f}  ({r_derived-r_direct:+.4f})")
    print(f"  C. 堆叠 (基因型+组分预测值):            r = {r_stack:.4f}  ({r_stack-r_direct:+.4f})")
    print(f"  D. 组分线性组合 (不含基因型):           r = {r_stack2:.4f}  ({r_stack2-r_direct:+.4f})")
    print()
    print(f"  参考: 粒数 r={np.corrcoef(y_ls, oof_ls)[0,1]:.3f}, "
          f"百粒重 r={np.corrcoef(y_sw, oof_sw)[0,1]:.3f}")


if __name__ == "__main__":
    main()
