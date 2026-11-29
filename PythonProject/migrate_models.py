"""为已有 final_*.pkl 模型补充元数据 (snp_md5 / n_snp / 训练指标)

背景: 早期 train_final.py 只保存 {model, sklearn_version};
      新版预测脚本需要 snp_md5 校验模型与 SNP 列表是否匹配。
本脚本不重训模型, 只把元数据补进 pkl。
"""
import os
import glob
import pickle
import hashlib
import pandas as pd

MODEL_DIR = "outputs/models"
SNP_LIST = "outputs/final_snp_list.txt"
SUMMARY = os.path.join(MODEL_DIR, "final_summary.csv")

with open(SNP_LIST, "rb") as f:
    raw = f.read()
snp_md5 = hashlib.md5(raw).hexdigest()
n_snp = len([l for l in raw.decode().splitlines() if l.strip()])
print(f"SNP 列表: {n_snp} 个, md5 前8位 = {snp_md5[:8]}")

summary = None
if os.path.exists(SUMMARY):
    summary = pd.read_csv(SUMMARY).set_index("性状")

for path in sorted(glob.glob(os.path.join(MODEL_DIR, "final_*.pkl"))):
    trait = os.path.basename(path)[len("final_"):-len(".pkl")]
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict):
        meta = obj
    else:
        meta = {"model": obj}
    meta["snp_md5"] = snp_md5
    meta["n_snp"] = n_snp
    if summary is not None and trait in summary.index:
        row = summary.loc[trait]
        meta.setdefault("cv_r2", float(row["CV_R2"]))
        meta.setdefault("cv_r", float(row["CV_r"]))
        meta.setdefault("alpha", int(row["alpha"]))
        meta.setdefault("n_train", int(row["n"]))
    with open(path, "wb") as f:
        pickle.dump(meta, f)
    print(f"  已更新: {trait}  (keys={sorted(meta.keys())})")

print("迁移完成")
