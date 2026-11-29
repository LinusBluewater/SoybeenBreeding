"""GWAS: TASSEL MLM 封装 + 结果解析 (FDR 校正)"""
import os
import re
import subprocess
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


# ---------------- TASSEL 输入生成 ----------------

def write_hapmap(geno_df, path, verbose=True):
    """0/1/2 编码 -> TASSEL Hapmap (0->A, 2->C, 1->R, 缺失->N)"""
    samples = list(geno_df.index)
    header = (["rs#", "alleles", "chrom", "pos", "strand", "assembly#",
               "center", "protLSID", "assayLSID", "panelLSID", "QCcode"]
              + samples)
    with open(path, "w") as f:
        f.write("\t".join(header) + "\n")
        for col in geno_df.columns:
            chrom, pos = col.replace("chr", "").split("_")
            v = geno_df[col].values
            letters = np.where(np.isnan(v), "N",
                               np.where(v == 0, "A", np.where(v == 2, "C", "R")))
            row = [col, "A/C", chrom, pos, "+", "NA", "NA", "NA", "NA", "NA", "NA"]
            row += list(letters)
            f.write("\t".join(row) + "\n")
    if verbose:
        print(f"  Hapmap: {path} ({len(geno_df.columns)} SNP × {len(samples)} 样本)")


def write_trait_file(pheno_df, geno_df, path, verbose=True):
    """品种级表型 -> TASSEL 表型文件 (<Trait> 表头, -999 缺失)"""
    # 基因型样本名 AAF0001-W -> 数字 1 (每数字取第一个)
    num_to_name = {}
    for name in geno_df.index:
        m = re.match(r"\D*(\d+)", name)
        if m:
            num_to_name.setdefault(int(m.group(1)), name)

    traits = list(pheno_df.columns)
    with open(path, "w") as f:
        f.write("\t".join(["<Trait>"] + traits) + "\n")
        for num, name in num_to_name.items():
            row = [name]
            for t in traits:
                if num in pheno_df.index and pd.notna(pheno_df.loc[num, t]):
                    row.append(f"{pheno_df.loc[num, t]:.4f}")
                else:
                    row.append("-999")
            f.write("\t".join(row) + "\n")
    if verbose:
        print(f"  Trait:  {path} ({len(num_to_name)} 样本 × {len(traits)} 性状)")


# ---------------- TASSEL 调用 ----------------

def _run(cmd, log_path, verbose=True):
    if verbose:
        print("  $ " + " ".join(cmd))
    with open(log_path, "w") as log:
        p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        tail = ""
        with open(log_path, errors="ignore") as log:
            tail = "".join(log.readlines()[-15:])
        raise RuntimeError(f"TASSEL 运行失败 (code={p.returncode})\n{tail}")


def build_command(tassel_script, memory, forks_spec):
    """构造 TASSEL 命令; 兼容 Windows .bat 与 Linux .pl"""
    if tassel_script.endswith(".bat"):
        return [tassel_script, f"-Xmx{memory}"] + forks_spec
    return ["perl", tassel_script, f"-Xmx{memory}"] + forks_spec


def run_kinship(tassel_script, hapmap, out_prefix, memory="8g",
                log_path="tassel_kinship.log", verbose=True):
    cmd = build_command(tassel_script, memory, [
        "-fork1", "-h", hapmap, "-KinshipPlugin", "-endPlugin",
        "-export", out_prefix, "-runfork1"])
    _run(cmd, log_path, verbose)
    return out_prefix + ".txt"


def run_mlm(tassel_script, hapmap, traits, kinship, out_prefix,
            memory="16g", log_path="tassel_mlm.log", verbose=True):
    cmd = build_command(tassel_script, memory, [
        "-fork1", "-h", hapmap,
        "-fork2", "-r", traits,
        "-fork3", "-k", kinship,
        "-combine4", "-input1", "-input2", "-intersect",
        "-combine5", "-input4", "-input3",
        "-mlm", "-mlmVarCompEst", "P3D", "-mlmCompressionLevel", "Optimum",
        "-mlmOutputFile", out_prefix,
        "-runfork1", "-runfork2", "-runfork3"])
    _run(cmd, log_path, verbose)
    return out_prefix


# ---------------- 结果解析 ----------------

def parse_mlm_stats(stats_path):
    """解析 TASSEL MLM stats 文件"""
    df = pd.read_csv(stats_path, sep="\t")
    df = df[df["Marker"] != "None"].dropna(subset=["p"])
    return df


def significant_snps(stats_df, fdr=0.05, trait_name_map=None):
    """按性状做 FDR 校正, 输出显著位点表"""
    trait_name_map = trait_name_map or {}
    records = []
    for trait in stats_df["Trait"].unique():
        sub = stats_df[stats_df["Trait"] == trait].copy()
        _, q, _, _ = multipletests(sub["p"], method="fdr_bh")
        sub["FDR"] = q
        sig = sub[sub["FDR"] < fdr]
        for _, r in sig.iterrows():
            records.append({
                "性状": trait_name_map.get(trait, trait),
                "染色体": int(r["Chr"]),
                "位置": int(r["Pos"]),
                "p值": r["p"],
                "FDR": r["FDR"],
                "R2": round(float(r["MarkerR2"]) * 100, 2),
                "加性效应": round(float(r["add_effect"]), 3)
                if pd.notna(r["add_effect"]) else np.nan,
            })
    if not records:
        return pd.DataFrame(columns=["性状", "染色体", "位置", "p值", "FDR",
                                     "R2", "加性效应"])
    return pd.DataFrame(records).sort_values(["性状", "FDR"])


def run_pipeline(geno_df, pheno_df, cfg, fdr=0.05, verbose=True):
    """完整 GWAS 流程: 生成输入 -> kinship -> MLM -> 显著位点"""
    os.makedirs(cfg.gwas_dir, exist_ok=True)
    hapmap = os.path.join(cfg.gwas_dir, "gwas.hmp.txt")
    traits = os.path.join(cfg.gwas_dir, "gwas_trait.txt")
    kin = os.path.join(cfg.gwas_dir, "gwas_kin")
    mlm = os.path.join(cfg.gwas_dir, "mlm_result")

    write_hapmap(geno_df, hapmap, verbose)
    write_trait_file(pheno_df, geno_df, traits, verbose)

    kin_file = run_kinship(cfg.tassel_script, hapmap, kin, verbose=verbose)
    run_mlm(cfg.tassel_script, hapmap, traits, kin_file, mlm, verbose=verbose)

    stats_files = [f for f in os.listdir(cfg.gwas_dir)
                   if f.startswith("mlm_result") and f.endswith("_stats.txt")]
    if not stats_files:
        raise RuntimeError("未找到 MLM stats 输出文件")
    stats = parse_mlm_stats(os.path.join(cfg.gwas_dir, stats_files[0]))
    sig = significant_snps(stats, fdr=fdr)

    out = os.path.join(cfg.gwas_dir, "mlm_significant_snps.csv")
    sig.to_csv(out, index=False, encoding="utf-8-sig")
    if verbose:
        print(f"  显著位点 (FDR<{fdr}): {len(sig)} 个 -> {out}")
    return sig
