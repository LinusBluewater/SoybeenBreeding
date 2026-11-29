"""育种设计: 选择指数 / 关键位点互补性 / 遗传距离 / 亲本推荐"""
import os
import pickle
import numpy as np
import pandas as pd

from .config import TRAITS, DEFAULT_WEIGHTS
from .genotype import load_genotypes, load_snp_list
from .modeling import load_model, file_md5
from .predicting import predict_traits


def compute_index(pred_df, weights=None, verbose=True):
    """选择指数: 各性状 z-score 后加权, 归一化到 0-100"""
    weights = weights or DEFAULT_WEIGHTS
    weights = {t: float(weights.get(t, 0.0)) for t in TRAITS}
    total_w = sum(weights.values())
    if total_w <= 0:
        raise ValueError("权重之和必须大于 0")

    df = pred_df[[t for t in TRAITS if t in pred_df.columns]]
    z = (df - df.mean()) / df.std(ddof=0).replace(0, 1.0)
    I = sum(z[t] * w for t, w in weights.items() if w > 0 and t in z.columns)
    rng = I.max() - I.min()
    I = (I - I.min()) / rng * 100 if rng > 0 else I * 0 + 50

    if verbose:
        print(f"  选择指数权重: { {k: v for k, v in weights.items() if v > 0} }")
        top5 = I.sort_values(ascending=False).head(5)
        print("  Top5 候选: " + ", ".join(f"{n}({v:.1f})" for n, v in top5.items()))
    return I


def _key_sites(cfg, top_frac=0.05, verbose=True):
    """关键位点: 各性状 |β| 前 top_frac 的并集 + MLM 显著位点权重"""
    snp_names = [n for n, _ in load_snp_list(cfg.snp_list)]
    n_snp = len(snp_names)
    mask = np.zeros(n_snp, dtype=bool)
    for trait in TRAITS:
        try:
            model, _, _, _ = load_model(trait, cfg, verbose=False)
        except FileNotFoundError:
            continue
        beta = np.abs(model.coef_)
        top_n = max(int(n_snp * top_frac), 100)
        mask[np.argsort(beta)[-top_n:]] = True

    weights = np.ones(int(mask.sum()), dtype=np.float32)
    mlm_csv = os.path.join(cfg.gwas_dir, "mlm_significant_snps.csv")
    n_mlm = 0
    if os.path.exists(mlm_csv):
        d = pd.read_csv(mlm_csv)
        mlm_set = {f"chr{int(r['染色体'])}_{int(r['位置'])}"
                   for _, r in d.iterrows()}
        for i, s in enumerate(np.array(snp_names)[mask]):
            if s in mlm_set:
                weights[i] = 2.0
                n_mlm += 1

    if verbose:
        print(f"  关键位点: {int(mask.sum())} / {n_snp}, "
              f"其中 GWAS 验证位点加权×2: {n_mlm} 个")
    return mask, weights


def compute_complementarity(geno_df, cfg, top_frac=0.05, verbose=True):
    """两亲本在关键位点上互补等位基因的比例"""
    mask, w = _key_sites(cfg, top_frac, verbose=verbose)
    Xk = geno_df.values[:, mask]
    is0 = (Xk == 0).astype(np.float32)
    is2 = (Xk == 2).astype(np.float32)
    w0 = is0 * w[None, :]
    w2 = is2 * w[None, :]
    diff = (is0 @ w2.T + is2 @ w0.T) / w.sum()
    np.fill_diagonal(diff, 0)
    if verbose:
        off = diff[~np.eye(len(diff), dtype=bool)]
        print(f"  平均互补性: {off.mean():.3f}")
    return pd.DataFrame(diff, index=geno_df.index, columns=geno_df.index)


def compute_genetic_distance(geno_df, verbose=True):
    """基因组关系矩阵 G -> 遗传距离 (2 - 2G)"""
    X = geno_df.values.astype(np.float64)
    p = np.nan_to_num(np.nanmean(X / 2.0, axis=0), nan=0.5)
    Xc = np.nan_to_num(X - 2 * p, nan=0.0)
    denom = 2 * np.sum(p * (1 - p))
    G = (Xc @ Xc.T) / denom
    np.fill_diagonal(G, 1.0)
    dist = np.clip(2 - 2 * G, 0, None)
    np.fill_diagonal(dist, 0)
    if verbose:
        off = dist[~np.eye(len(dist), dtype=bool)]
        print(f"  平均遗传距离: {off.mean():.3f} (2=无关个体)")
    return pd.DataFrame(dist, index=geno_df.index, columns=geno_df.index)


def recommend_crosses(geno_df, pred_df, cfg, weights=None, top_n=10, verbose=True):
    """多目标打分推荐杂交组合"""
    I = compute_index(pred_df, weights, verbose=verbose)
    I = I.reindex(geno_df.index).dropna()
    keep = I.index
    comp = compute_complementarity(geno_df.loc[keep], cfg, verbose=verbose)
    dist = compute_genetic_distance(geno_df.loc[keep], verbose=verbose)

    names = list(keep)
    I_arr = I.values
    comp_arr, dist_arr = comp.values, dist.values

    records = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            exp_i = (I_arr[i] + I_arr[j]) / 2
            c, d = comp_arr[i, j], dist_arr[i, j]
            records.append({
                "亲本A": names[i], "亲本B": names[j],
                "亲本A育种值": round(float(I_arr[i]), 1),
                "亲本B育种值": round(float(I_arr[j]), 1),
                "后代期望": round(float(exp_i), 1),
                "互补性": round(float(c), 3),
                "遗传距离": round(float(d), 3),
                "综合得分": round(float(exp_i * (1 + c) * (1 + d / 4)), 1),
            })
    df = pd.DataFrame(records).sort_values("综合得分", ascending=False).head(top_n)
    if verbose:
        print(f"\n推荐组合 Top{top_n}:")
        print(df.to_string(index=False))
    return df


def design_crosses(geno_path, cfg, weights=None, top_n=10, out_path=None,
                   verbose=True):
    """高层入口: 基因型 -> 预测 -> 推荐亲本组合"""
    pred = predict_traits(geno_path, cfg, verbose=verbose)
    pred = pred.set_index("品种")

    # 互补性/距离需要基因型矩阵
    snp_names = [n for n, _ in load_snp_list(cfg.snp_list)]
    geno = load_genotypes(geno_path, snp_names, verbose=False)

    rec = recommend_crosses(geno, pred, cfg, weights=weights, top_n=top_n,
                            verbose=verbose)
    if out_path:
        rec.to_csv(out_path, index=False, encoding="utf-8-sig")
        if verbose:
            print(f"\n推荐结果已保存: {out_path}")
    return rec
