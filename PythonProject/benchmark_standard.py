"""
SoyNAM 标准协议基准测试 (与已发表结果可比)

文献协议 (Xavier et al. 2018 G3; Diers et al. 2018 G3):
  - 目标: 每品系跨环境表型均值 (或单环境表型)
  - 交叉验证: 按品系 5-fold (预测未测品系)
  - 指标: 预测值与观测值的相关系数 r

对照实验:
  A. 文献协议 (表型均值) -- 与已发表 r≈0.5-0.6 对比
  B. 我们的协议 (BLUP 育种值) -- 之前结果
  C. 阴性对照: 打乱标签 -- 应 ≈0
  D. 阳性对照: 已知遗传力估算

同时输出遗传力估计, 与文献 (yield h²≈0.6-0.7) 对比
"""
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.model_selection import KFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from src.blup import extract_blup

SEED = 42


def make_model():
    return Ridge(alpha=3000)


def cv_r(X, y, kf, seed_perm=None):
    """按行 5-fold CV; seed_perm 非空时打乱标签(阴性对照)"""
    if seed_perm is not None:
        y = np.random.RandomState(seed_perm).permutation(y)
    oof = np.zeros(len(y))
    for tr, te in kf.split(X):
        m = make_model()
        m.fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
    return np.corrcoef(y, oof)[0, 1]


def main():
    print("=" * 62)
    print("SoyNAM 基准测试: 标准协议 vs 我们的协议 + 对照实验")
    print("=" * 62)

    geno = pd.read_csv("data/geno.csv", index_col=0)
    pheno = pd.read_csv("data/pheno.csv", index_col=0)
    print(f"基因型: {geno.shape}, 表型: {pheno.shape}")
    print(f"环境数: {pheno['environ'].nunique()}, 年份: {sorted(pheno['year'].unique())}")

    # ---- 目标 A: 文献协议 = 每品系跨环境表型均值 ----
    y_mean = pheno.groupby("strain")["yield"].mean()

    # ---- 目标 B: 我们的协议 = BLUP 育种值 ----
    blup_df = extract_blup(pheno, "yield", verbose=False)["blup_df"]

    # ---- 共同品种 ----
    common = geno.index.intersection(y_mean.index).intersection(blup_df.index)
    X_raw = geno.loc[common].values.astype(np.float32)
    yA = y_mean.loc[common].values
    yB = blup_df.loc[common, "gebv"].values
    print(f"共同品种: {len(common)}")

    imp = SimpleImputer(strategy="most_frequent")
    scl = StandardScaler()
    X = scl.fit_transform(imp.fit_transform(X_raw))

    kf = KFold(5, shuffle=True, random_state=SEED)

    print("\n" + "=" * 62)
    print("结果")
    print("=" * 62)

    rA = cv_r(X, yA, kf)
    print(f"  A. 文献协议 (表型均值作为目标):        r = {rA:.4f}")
    print(f"     文献参考: Xavier 2018 GBLUP yield ≈ 0.5~0.6")

    rB = cv_r(X, yB, kf)
    print(f"  B. 我们的协议 (BLUP 育种值作为目标):    r = {rB:.4f}")

    print("\n  阴性对照 (打乱标签, 应 ≈ 0):")
    for s in [1, 2, 3]:
        rp = cv_r(X, yA, kf, seed_perm=s)
        print(f"    打乱种子 {s}: r = {rp:+.4f}")

    # ---- 遗传力估计 (与文献对比) ----
    print("\n" + "=" * 62)
    print("数据属性对照")
    print("=" * 62)
    h2 = extract_blup(pheno, "yield", verbose=False)["var_comp"]["h2"]
    print(f"  遗传力 h² = {h2:.3f}   (文献: SoyNAM yield h² ≈ 0.6~0.7)")
    print(f"  理论最优 r ≈ √h² = {np.sqrt(h2):.3f}")
    print(f"  A 协议实测 r={rA:.3f}, 达到理论上限的 {rA/np.sqrt(h2)*100:.0f}%")
    print(f"  B 协议实测 r={rB:.3f}, 达到理论上限的 {rB/np.sqrt(h2)*100:.0f}%")


if __name__ == "__main__":
    main()
