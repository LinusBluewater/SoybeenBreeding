"""基因型读取: VCF / 基因型矩阵 CSV, 染色体归一化与参考基因组校验"""
import os
import re
import gzip
import zipfile
import numpy as np
import pandas as pd


# 训练所用参考基因组: Wm82.gnm2 的 chr1 长度
# gnm1 (55,916,000) 与 gnm2 (56,831,553) 仅差 1.6%, 容差需收紧
WM82V2_CHR1_LEN = 56_831_553
GENOME_LEN_TOLERANCE = 0.005
MISSING_SNP_ERROR = 0.90


def normalize_chrom(s):
    """'1' / 'chr1' / 'Chr01' -> 1; 无法解析返回 None"""
    if s is None:
        return None
    t = str(s).strip()
    if not t:
        return None
    for prefix in ("chr", "Chr", "CHR"):
        if t.startswith(prefix):
            t = t[len(prefix):].strip()
            break
    if not t:
        return None
    t = t.lstrip("0")
    return int(t) if t.isdigit() and t else None


def encode_gt(gt):
    """GT: 0/0->0, 0/1->1, 1/1->2, ./.->nan"""
    if gt.startswith("./") or gt.startswith(".|"):
        return np.nan
    a, b = gt[0], gt[2]
    if a == "." or b == ".":
        return np.nan
    return float(int(a) + int(b))


def load_snp_list(path):
    """训练 SNP 列表 -> [(chrX_pos 名称, (chr, pos))]"""
    pairs = []
    with open(path) as f:
        for line in f:
            name = line.strip()
            if not name:
                continue
            parts = name.replace("chr", "").split("_")
            pairs.append((name, (int(parts[0]), int(parts[1]))))
    return pairs


def check_reference_genome(contigs, verbose=True):
    """依据 chr1 长度校验参考基因组是否为 Wm82.gnm2"""
    if 1 not in contigs:
        if verbose:
            print("  [提示] VCF 未提供 ##contig 长度, 跳过参考基因组校验")
        return None
    L = contigs[1]
    dev = abs(L - WM82V2_CHR1_LEN) / WM82V2_CHR1_LEN
    if verbose:
        print(f"  参考基因组校验: chr1 长度 {L:,} "
              f"(训练集 Wm82.gnm2 为 {WM82V2_CHR1_LEN:,})")
    if dev > GENOME_LEN_TOLERANCE:
        hint = ""
        if abs(L - 55_916_000) / 55_916_000 < 0.01:
            hint = " (检测到 Wm82.gnm1 / a1, 训练集用的是 gnm2 / a2)"
        raise ValueError(
            f"参考基因组不匹配! VCF chr1={L:,}, 训练集为 {WM82V2_CHR1_LEN:,}{hint}。"
            f"坐标会错位, 预测结果无意义。请将新品种重新比对到 Wm82.gnm2。")


def read_vcf(vcf_path, snp_pairs, verbose=True):
    """从 VCF 提取训练位点 (支持 .vcf / .vcf.gz / .vcf.zip)"""
    snp_target = {pos: name for name, pos in snp_pairs}

    if vcf_path.endswith(".zip"):
        z = zipfile.ZipFile(vcf_path)
        fh = z.open(z.namelist()[0])
        lines = (line.decode("utf-8", "ignore") for line in fh)
    elif vcf_path.endswith(".gz"):
        fh = gzip.open(vcf_path, "rt")
        lines = fh
    else:
        fh = open(vcf_path, "rt")
        lines = fh

    samples = None
    contigs = {}
    found = {}
    try:
        for line in lines:
            if line.startswith("##contig"):
                m = re.search(r"ID=([^,>]+),length=(\d+)", line)
                if m:
                    c = normalize_chrom(m.group(1))
                    if c is not None:
                        contigs[c] = int(m.group(2))
                continue
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                samples = line.rstrip("\n").split("\t")[9:]
                for name in snp_target.values():
                    found[name] = np.full(len(samples), np.nan, dtype=np.float32)
                continue
            if samples is None:
                continue
            fields = line.rstrip("\n").split("\t")
            chrom = normalize_chrom(fields[0])
            if chrom is None:
                continue
            key = (chrom, int(fields[1]))
            if key in snp_target:
                name = snp_target[key]
                gts = [fields[9 + i].split(":")[0] for i in range(len(samples))]
                found[name] = np.array([encode_gt(g) for g in gts], dtype=np.float32)
    finally:
        fh.close()

    if samples is None:
        raise ValueError("VCF 无 #CHROM 表头, 文件格式错误")
    if contigs:
        check_reference_genome(contigs, verbose=verbose)

    mat = np.array([found[name] for name, _ in snp_pairs], dtype=np.float32).T
    n_missing = sum(1 for name, _ in snp_pairs if np.isnan(found[name]).all())
    frac = n_missing / len(snp_pairs)
    if verbose:
        print(f"  VCF 样本数: {len(samples)}")
        print(f"  训练 SNP {len(snp_pairs)} 个: 命中 {len(snp_pairs)-n_missing} 个, "
              f"缺失 {n_missing} 个 ({frac*100:.1f}%, 将由预处理器填充)")
    if frac > MISSING_SNP_ERROR:
        raise ValueError(
            f"{frac*100:.1f}% 的训练位点缺失, 输入 VCF 与训练位点集合几乎不重叠。"
            f"请确认: ① 参考基因组为 Wm82.gnm2; ② variant calling 流程一致。")
    if verbose and frac > 0.5:
        print("  [警告] 超过一半训练位点缺失, 请确认位点集合与参考基因组")
    return pd.DataFrame(mat, index=samples,
                        columns=[n for n, _ in snp_pairs])


def read_matrix(csv_path, snp_names, verbose=True):
    """基因型矩阵 CSV (列名 chrX_pos); 缺列置 NaN, 多余列忽略"""
    geno = pd.read_csv(csv_path, index_col=0)
    missing = set(snp_names) - set(geno.columns)
    extra = set(geno.columns) - set(snp_names)
    if verbose:
        if missing:
            print(f"  [警告] 缺失 {len(missing)} 个 SNP (将由预处理器填充)")
        if extra:
            print(f"  [提示] 输入含 {len(extra)} 个训练集之外的 SNP, 已忽略")
    for s in missing:
        geno[s] = np.nan
    return geno[snp_names]


def load_genotypes(path, snp_names, verbose=True):
    """统一入口: 依据扩展名选择 VCF / CSV 解析"""
    pairs = [(n, tuple(int(x) for x in n.replace("chr", "").split("_")))
             for n in snp_names]
    if path.endswith((".vcf", ".vcf.gz", ".vcf.zip", ".zip")):
        return read_vcf(path, pairs, verbose=verbose)
    return read_matrix(path, snp_names, verbose=verbose)
