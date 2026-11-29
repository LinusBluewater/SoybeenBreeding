"""混合线性模型提取 BLUP 育种值"""
import warnings
import numpy as np
import pandas as pd
from statsmodels.regression.mixed_linear_model import MixedLM

warnings.filterwarnings("ignore")


def extract_blup(pheno_df, trait, env_col="environ", group_col="strain",
                 method="bfgs", maxiter=1000, min_envs_per_strain=2,
                 verbose=True):
    """trait ~ C(env) + (1|group)  ->  BLUP / GEBV / h2

    返回 dict: blup_df(strain, blup, gebv, n_envs, n_obs), grand_mean, var_comp
    """
    keep = [group_col, env_col, trait]
    df = pheno_df[keep].copy().dropna(subset=[trait])

    # yield 是 Python 关键字, patsy 公式里需改名
    formula_trait = trait
    if trait in ("yield", "class", "return", "import"):
        formula_trait = trait + "_y"
        df = df.rename(columns={trait: formula_trait})

    env_count = df.groupby(group_col)[env_col].nunique()
    df = df[df[group_col].isin(env_count[env_count >= min_envs_per_strain].index)]

    if verbose:
        print(f"  [BLUP] {len(df)} 条记录, {df[group_col].nunique()} 个品种, "
              f"{df[env_col].nunique()} 个环境")

    mdf = MixedLM.from_formula(f"{formula_trait} ~ C({env_col})",
                               data=df, groups=df[group_col]).fit(
        method=method, maxiter=maxiter, disp=False)

    blup = pd.Series({k: float(v.iloc[0]) for k, v in mdf.random_effects.items()},
                     name="blup")
    meta = df.groupby(group_col).agg(
        n_envs=(env_col, "nunique"), n_obs=(formula_trait, "size"))
    blup_df = pd.DataFrame({"blup": blup}).join(meta)

    sigma2_u = float(mdf.cov_re.iloc[0, 0])
    sigma2_e = float(mdf.scale)
    grand_mean = float(df[formula_trait].mean())
    n_per = df.groupby(group_col).size().mean()
    h2 = sigma2_u / (sigma2_u + sigma2_e / n_per)

    blup_df["gebv"] = grand_mean + blup_df["blup"]

    if verbose:
        print(f"  [BLUP] sigma2_u={sigma2_u:.0f}, sigma2_e={sigma2_e:.0f}, "
              f"h2={h2:.3f}, mean={grand_mean:.1f}")

    return {"blup_df": blup_df, "grand_mean": grand_mean,
            "var_comp": {"sigma2_u": sigma2_u, "sigma2_e": sigma2_e, "h2": h2},
            "model": mdf}
