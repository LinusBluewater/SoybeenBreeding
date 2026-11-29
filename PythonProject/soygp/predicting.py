"""预测: 基因型 -> 多性状预测值 (可选置信区间)"""
import numpy as np
import pandas as pd

from .config import TRAITS
from .genotype import load_genotypes, load_snp_list
from .modeling import load_model, file_md5


def predict_traits(geno_path, cfg, traits=None, with_ci=False, verbose=True):
    """对输入基因型预测指定性状

    返回 DataFrame: 品种 | 性状1 | 性状2 | ... [| 性状1_低 | 性状1_高 ...]
    """
    traits = traits or TRAITS
    snp_pairs = load_snp_list(cfg.snp_list)
    snp_names = [n for n, _ in snp_pairs]
    cur_md5 = file_md5(cfg.snp_list)

    if verbose:
        print(f"[1/2] 加载基因型: {geno_path}")
    geno = load_genotypes(geno_path, snp_names, verbose=verbose)
    if verbose:
        print(f"  {geno.shape[0]} 个品种 × {geno.shape[1]} 个 SNP")

    if verbose:
        print(f"[2/2] 预测 {len(traits)} 个性状...")
    out = {"品种": geno.index.tolist()}
    for trait in traits:
        try:
            model, imp, scl, meta = load_model(trait, cfg,
                                               expected_md5=cur_md5, verbose=verbose)
        except FileNotFoundError:
            if verbose:
                print(f"  {trait:8s} ⊘  跳过 (模型不存在)")
            continue

        X = scl.transform(imp.transform(geno.values.astype(np.float32)))
        pred = model.predict(X)
        out[trait] = np.round(pred, 2)

        if with_ci and isinstance(meta, dict) and "resid_std" in meta:
            half = 1.96 * meta["resid_std"]
            out[f"{trait}_低"] = np.round(pred - half, 2)
            out[f"{trait}_高"] = np.round(pred + half, 2)

        if verbose:
            print(f"  {trait:8s} ✓  范围 [{pred.min():.2f}, {pred.max():.2f}]")

    return pd.DataFrame(out)
