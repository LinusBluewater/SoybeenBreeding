"""
新机器学习模型：XGBoost，合并 SoyNAM(下载数据) + 600群体(真实数据)
训练基因型预测表型模型 (目标性状: 百粒重)

数据:
  SoyNAM: 5544品种, 4611芯片SNP (gnm1坐标), 百粒重BLUP
  600群体: 426品种, 50009重测序SNP (gnm2坐标), 两年均值百粒重

SNP对齐: 窗口匹配 (SoyNAM位点 ±500bp 在VCF中找对应, 实测84.4%匹配)

模型: XGBoost (梯度提升树, Gill 2022证明在大豆上优于深度学习)
对比: Ridge (rrBLUP基准)

评估: 5-fold CV, 对比 单独 vs 合并
"""
import re
import zipfile
import bisect
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.model_selection import KFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
import xgboost as xgb

GENO_SOY = "data/geno.csv"
GENO_600 = "data/geno_600.csv"
BLUP_SIZE = "outputs/blup/blup_size.csv"
VCF = "PhysicData/600.maf0.05.miss0.1.vcf.zip"
WINDOW = 500

SEED = 42
N_FOLDS = 5


def match_snps():
    """窗口匹配: SoyNAM(gnm1) -> 600(gnm2), 返回 [(soy_chr, soy_pos, snp600_name)]"""
    print("=" * 50)
    print("1. SNP 窗口匹配 (gnm1 -> gnm2)")

    geno_soy_cols = pd.read_csv(GENO_SOY, index_col=0, nrows=1).columns
    soy_pos = {}
    soy_names = {}
    for c in geno_soy_cols:
        m = re.match(r"Gm(\d+)_(\d+)_", c)
        if m:
            ch, pos = int(m.group(1)), int(m.group(2))
            soy_pos.setdefault(ch, []).append(pos)
            soy_names[(ch, pos)] = c
    for ch in soy_pos:
        soy_pos[ch].sort()
    print(f"  SoyNAM 位点: {len(soy_names)} 个")

    # 扫描 VCF
    matched = {}   # (ch, soy_pos) -> (vcf_pos, dist)
    z = zipfile.ZipFile(VCF)
    f = z.open(z.namelist()[0])
    for line in f:
        line = line.decode("utf-8", "ignore")
        if line.startswith("#"):
            continue
        fields = line.split("\t")
        ch = int(fields[0]); pos = int(fields[1])
        if ch in soy_pos:
            arr = soy_pos[ch]
            i = bisect.bisect_left(arr, pos - WINDOW)
            while i < len(arr) and arr[i] <= pos + WINDOW:
                key = (ch, arr[i])
                d = abs(pos - arr[i])
                if key not in matched or d < matched[key][1]:
                    matched[key] = (pos, d)
                i += 1
    f.close()

    result = []
    for (ch, pos), (vcf_pos, d) in matched.items():
        result.append((ch, pos, f"chr{ch}_{vcf_pos}"))
    print(f"  匹配: {len(result)}/{len(soy_names)} ({len(result)/len(soy_names)*100:.1f}%)")
    return result


def load_soy(mapping):
    """SoyNAM 基因型 (3893位点) + 百粒重 BLUP"""
    geno = pd.read_csv(GENO_SOY, index_col=0)
    cols = [soy_name for (ch, pos), soy_name in
            (( (m[0], m[1]), f"Gm{m[0]:02d}_{m[1]}_") for m in mapping)]
    # 用原始列名匹配
    all_cols = {c: (int(re.match(r"Gm(\d+)_(\d+)_", c).group(1)),
                    int(re.match(r"Gm(\d+)_(\d+)_", c).group(2)))
                for c in geno.columns if re.match(r"Gm\d+_\d+_", c)}
    keep = []
    target = set((m[0], m[1]) for m in mapping)
    for c, key in all_cols.items():
        if key in target:
            keep.append(c)
    X = geno[keep]

    pheno = pd.read_csv(BLUP_SIZE, index_col=0)
    common = X.index.intersection(pheno.index)
    X = X.loc[common]
    y = pheno.loc[common, "gebv"]
    return X, y


def load_600(mapping):
    """600群体基因型: 从 VCF 提取匹配位点 + 两年均值百粒重"""
    # 匹配位点的 gnm2 坐标集合
    target = {}
    for (soy_ch, soy_pos, snp_name) in mapping:
        m = re.match(r"chr(\d+)_(\d+)", snp_name)
        target[(int(m.group(1)), int(m.group(2)))] = snp_name

    # 流式读 VCF, 提取匹配位点
    found = {}
    z = zipfile.ZipFile(VCF)
    f = z.open(z.namelist()[0])
    samples = None
    for line in f:
        line = line.decode("utf-8", "ignore")
        if line.startswith("##"):
            continue
        if line.startswith("#CHROM"):
            samples = line.rstrip("\n").split("\t")[9:]
            for name in target.values():
                found[name] = np.full(len(samples), np.nan, dtype=np.float32)
            continue
        if samples is None:
            continue
        fields = line.split("\t")
        ch, pos = int(fields[0]), int(fields[1])
        if (ch, pos) in target:
            name = target[(ch, pos)]
            gts = [fields[9 + i].split(":")[0] for i in range(len(samples))]
            vals = []
            for g in gts:
                if g.startswith("./") or g.startswith(".|"):
                    vals.append(np.nan)
                elif g[0] == "." or g[2] == ".":
                    vals.append(np.nan)
                else:
                    vals.append(float(int(g[0]) + int(g[2])))
            found[name] = np.array(vals, dtype=np.float32)
    f.close()

    # 只保留 AAF 样本
    all_names = [n for n, _ in sorted(target.items(), key=lambda x: x[1])]
    col_names = [target[(ch, pos)] for (ch, pos), _ in
                 sorted(((k, v) for k, v in target.items()), key=lambda x: x[1])]
    mat = np.array([found[n] for n in col_names], dtype=np.float32).T
    X = pd.DataFrame(mat, index=samples, columns=col_names)
    X = X[X.index.str.startswith("AAF")]

    # 两年均值 (复用 train_final 的逻辑)
    import re as _re
    pheno = {}
    for fname, sheet, header in [
        ("PhysicData/2022潍坊农科院考种表-给计算机.xlsx", "840份大豆品种", 0),
        ("PhysicData/2024年潍坊农科院考种-给计算机.xlsx", "山大栽培", 1),
    ]:
        df = pd.read_excel(fname, sheet_name=sheet, header=header)
        nums = df["种植编号"].ffill().astype(str).str.extract(r"(\d+)", expand=False)
        col = "百粒重g" if header == 0 else "百粒重"
        v = pd.to_numeric(df[col], errors="coerce")
        q1, q3 = np.percentile(v.dropna(), [25, 75]); iqr = q3 - q1
        mask = (v >= q1 - 3 * iqr) & (v <= q3 + 3 * iqr)
        sub = pd.DataFrame({"num": nums, "y": v}).loc[mask.values].dropna()
        sub["num"] = sub["num"].astype(int)
        pheno[fname] = sub.groupby("num")["y"].mean()

    common = sorted(set(pheno[list(pheno.keys())[0]].index) &
                    set(pheno[list(pheno.keys())[1]].index))
    y_series = (pheno[list(pheno.keys())[0]].loc[common] +
                pheno[list(pheno.keys())[1]].loc[common]) / 2

    geno_nums = geno.index.str.extract(r"AAF(\d+)-", expand=False).astype(int).values
    sample_idx = {}
    for i, n in enumerate(geno_nums):
        if n not in sample_idx:
            sample_idx[n] = i
    aligned = [(n, sample_idx[n]) for n in y_series.index if n in sample_idx]
    X = X.iloc[[a[1] for a in aligned]]
    y = y_series.loc[[a[0] for a in aligned]]
    return X, y


def cv_eval(X, y, model_fn, name):
    """5-fold CV"""
    kf = KFold(N_FOLDS, shuffle=True, random_state=SEED)
    r2s, rs = [], []
    for tr, te in kf.split(X):
        X_tr, X_te = X[tr], X[te]
        m = model_fn()
        m.fit(X_tr, y[tr])
        p = m.predict(X_te)
        r2s.append(r2_score(y[te], p))
        rs.append(np.corrcoef(y[te], p)[0, 1])
    return np.mean(r2s), np.mean(rs)


def main():
    mapping = match_snps()
    if len(mapping) < 1000:
        print("匹配位点太少, 中止")
        return

    # ---- 加载两群体 ----
    print("\n" + "=" * 50)
    print("2. 加载两群体数据")
    X_soy, y_soy = load_soy(mapping)
    X_600, y_600 = load_600(mapping)
    print(f"  SoyNAM: {X_soy.shape[0]} 品种 × {X_soy.shape[1]} SNP (匹配位点)")
    print(f"  600群体: {X_600.shape[0]} 品种 × {X_600.shape[1]} SNP")

    # 预处理 (填充 + 标准化, 各群体内)
    def prep(X):
        X = SimpleImputer(strategy="most_frequent").fit_transform(X.values.astype(np.float32))
        return StandardScaler().fit_transform(X)

    X_soy_p, X_600_p = prep(X_soy), prep(X_600)

    # z-score 表型 (批次校正)
    y_soy_z = (y_soy - y_soy.mean()) / y_soy.std()
    y_600_z = (y_600 - y_600.mean()) / y_600.std()

    # 合并
    X_merged = np.vstack([X_soy_p, X_600_p])
    y_merged = np.concatenate([y_soy_z.values, y_600_z.values])

    # ---- 模型定义 ----
    def ridge_fn():
        return Ridge(alpha=10000)

    def xgb_fn():
        return xgb.XGBRegressor(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.3, reg_lambda=10,
            random_state=SEED, n_jobs=-1, verbosity=0,
        )

    # ---- 对比实验 ----
    print("\n" + "=" * 50)
    print("3. 模型对比 (5-fold CV, 目标: 百粒重)")
    print("=" * 50)
    print(f"{'数据':20s} {'Ridge r':>10s} {'XGBoost r':>12s} {'XGB-Ridge':>10s}")
    print("-" * 56)

    datasets = [("SoyNAM单独", X_soy_p, y_soy_z.values),
                ("600单独", X_600_p, y_600_z.values),
                ("合并", X_merged, y_merged)]
    for name, X, y in datasets:
        r2_r, r_r = cv_eval(X, y, ridge_fn, "ridge")
        r2_x, r_x = cv_eval(X, y, xgb_fn, "xgb")
        print(f"{name:20s} {r_r:>10.4f} {r_x:>12.4f} {r_x-r_r:>+10.4f}")


if __name__ == "__main__":
    main()
