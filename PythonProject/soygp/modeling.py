"""模型训练、保存与加载 (含元数据 / SNP 指纹 / 不确定性)"""
import os
import pickle
import hashlib
import numpy as np
import sklearn
from datetime import datetime
from sklearn.model_selection import KFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score


def cv_ridge(X, y, alphas, n_folds=5, seed=42):
    """5 折交叉验证选 alpha; 返回 (best_alpha, cv_r2, cv_r, oof_pred)"""
    kf = KFold(n_folds, shuffle=True, random_state=seed)
    splits = list(kf.split(X))

    best = (-np.inf, None, None)
    for a in alphas:
        oof = np.zeros(len(y))
        r2s, rs = [], []
        for tr, te in splits:
            m = Ridge(alpha=a)
            m.fit(X[tr], y[tr])
            oof[te] = m.predict(X[te])
            r2s.append(r2_score(y[te], oof[te]))
            rs.append(np.corrcoef(y[te], oof[te])[0, 1])
        mr2, mr = float(np.mean(r2s)), float(np.mean(rs))
        if mr2 > best[0]:
            best = (mr2, a, (mr, oof))
    return best[1], best[0], best[2][0], best[2][1]


def fit_and_save(trait, X_raw, y, cfg, snp_md5=None):
    """训练并保存单个性状的模型 + 预处理器

    返回评估指标 dict
    """
    imputer = SimpleImputer(strategy="most_frequent")
    X = imputer.fit_transform(X_raw)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    alpha, cv_r2, cv_r, oof = cv_ridge(X, y, cfg.alphas, cfg.n_folds, cfg.seed)
    resid_std = float(np.std(y - oof))

    model = Ridge(alpha=alpha)
    model.fit(X, y)

    meta = {
        "model": model,
        "sklearn_version": sklearn.__version__,
        "n_train": int(len(y)),
        "n_snp": int(X_raw.shape[1]),
        "cv_r2": cv_r2,
        "cv_r": cv_r,
        "alpha": int(alpha),
        "resid_std": resid_std,      # 用于预测区间
        "snp_md5": snp_md5,          # SNP 列表指纹
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    os.makedirs(cfg.models_dir, exist_ok=True)
    os.makedirs(cfg.prep_dir, exist_ok=True)
    with open(cfg.model_path(trait), "wb") as f:
        pickle.dump(meta, f)
    with open(cfg.prep_path(trait), "wb") as f:
        pickle.dump({"imputer": imputer, "scaler": scaler}, f)

    return {"CV_R2": cv_r2, "CV_r": cv_r, "alpha": alpha,
            "n": int(len(y)), "resid_std": resid_std}


def load_model(trait, cfg, expected_md5=None, verbose=True):
    """加载模型 + 预处理器; 校验 sklearn 版本与 SNP 指纹"""
    with open(cfg.model_path(trait), "rb") as f:
        meta = pickle.load(f)
    model = meta["model"] if isinstance(meta, dict) else meta

    if verbose:
        ver = meta.get("sklearn_version") if isinstance(meta, dict) else None
        if ver and ver != sklearn.__version__:
            print(f"  [警告] '{trait}' 模型 sklearn {ver}, 当前 {sklearn.__version__}")

    md5 = meta.get("snp_md5") if isinstance(meta, dict) else None
    if md5 and expected_md5 and md5 != expected_md5:
        raise ValueError(
            f"'{trait}' 模型与 SNP 列表不匹配! 模型 {md5[:8]} vs 列表 {expected_md5[:8]}")

    with open(cfg.prep_path(trait), "rb") as f:
        pp = pickle.load(f)
    return model, pp["imputer"], pp["scaler"], meta


def snp_list_md5(path):
    """SNP 列表指纹 (按内容规范化计算, 与换行符/操作系统无关)

    注意: 不能直接对文件字节取 md5 —— Windows(CRLF) 与 Linux(LF)
    写出的同一列表会得到不同指纹, 导致跨平台模型校验失败。
    """
    with open(path, "r", encoding="utf-8") as f:
        items = [line.strip() for line in f if line.strip()]
    normalized = "\n".join(items).encode("utf-8")
    return hashlib.md5(normalized).hexdigest()


# 兼容旧名称
file_md5 = snp_list_md5
