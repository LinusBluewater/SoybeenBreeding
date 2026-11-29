"""
统一预测脚本 v2：直接接受标准 VCF（重测序输出）或基因型矩阵

用法:
  python predict_physic.py 新品种.vcf.gz       # VCF 输入 (推荐, 重测序标准输出)
  python predict_physic.py 新品种.vcf          # 未压缩 VCF
  python predict_physic.py 新品种.csv          # 基因型矩阵 (兼容旧格式)

VCF 模式: 自动按 染色体+位置 提取训练用的 SNP 位点, 无需手动处理
  - 新品种测序比对到 Wm82.gnm2 后产出的 VCF 直接可用
  - 染色体名兼容 '1' / 'chr1' / 'Chr01'
  - 参考基因组自动校验 (依据 chr1 长度), 不匹配直接报错
  - 缺失的训练位点由训练预处理器填充 (并报告缺失比例)

CSV 模式: 列名需为 chr{染色体}_{位置} 格式 (如 chr1_742)
"""
import os
import re
import sys
import gzip
import pickle
import numpy as np
import pandas as pd
import sklearn

TRAITS = ["百粒重", "荚数", "粒数", "单株粒重", "株高", "节数"]
MODEL_DIR = "outputs/models"
PREP_DIR = "outputs/preprocessors"
SNP_LIST = "outputs/final_snp_list.txt"

_checked = set()


def snp_list_md5():
    """当前 SNP 列表文件的指纹"""
    import hashlib
    with open(SNP_LIST, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def load_trait(trait, expected_md5=None):
    """加载性状的模型和预处理器, 并校验 sklearn 版本与 SNP 列表指纹"""
    model_path = os.path.join(MODEL_DIR, f"final_{trait}.pkl")
    prep_path = os.path.join(PREP_DIR, f"final_{trait}.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型未找到: {model_path}\n请先运行 train_final.py")
    with open(model_path, "rb") as f:
        obj = pickle.load(f)
    model = obj["model"] if isinstance(obj, dict) else obj
    train_ver = obj.get("sklearn_version") if isinstance(obj, dict) else None
    cur = sklearn.__version__
    if train_ver and train_ver != cur and trait not in _checked:
        _checked.add(trait)
        print(f"  [警告] '{trait}' 模型 sklearn {train_ver}, 当前 {cur}")

    # SNP 列表指纹校验 (模型与 final_snp_list.txt 必须来自同一次训练)
    model_md5 = obj.get("snp_md5") if isinstance(obj, dict) else None
    if model_md5 and expected_md5 and model_md5 != expected_md5:
        raise ValueError(
            f"'{trait}' 模型与 SNP 列表不匹配!\n"
            f"  模型 md5={model_md5[:8]}, 列表 md5={expected_md5[:8]}\n"
            f"  请确认 outputs/models 与 outputs/final_snp_list.txt 来自同一次 train_final.py")

    with open(prep_path, "rb") as f:
        pp = pickle.load(f)
    return model, pp["imputer"], pp["scaler"]


def load_snp_list():
    """训练 SNP 列表: (chrX_pos 名称, (chr, pos))"""
    pairs = []
    for line in open(SNP_LIST):
        name = line.strip()
        if not name:
            continue
        parts = name.replace("chr", "").split("_")
        pairs.append((name, (int(parts[0]), int(parts[1]))))
    return pairs


def encode_gt(gt):
    """GT 0/0->0, 0/1->1, 1/1->2, ./.->nan"""
    if gt.startswith("./") or gt.startswith(".|"):
        return np.nan
    a, b = gt[0], gt[2]
    if a == "." or b == ".":
        return np.nan
    return float(int(a) + int(b))


def normalize_chrom(s):
    """染色体名归一化: '1' / 'chr1' / 'Chr01' / 'chr01' -> 1

    返回 int; 无法解析(如 scaffold)返回 None
    """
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


# 训练所用参考基因组: Wm82.gnm2 的 chr1 长度 (用于校验)
# 注意: gnm1 (55,916,000) 与 gnm2 (56,831,553) 仅差 1.6%, 容差必须收紧才能区分
WM82V2_CHR1_LEN = 56_831_553
GENOME_LEN_TOLERANCE = 0.005   # 允许 0.5% 偏差
MISSING_SNP_ERROR = 0.90       # 缺失超过 90% 直接报错


def check_reference_genome(contigs, verbose=True):
    """校验 VCF 的参考基因组是否为 Wm82.gnm2 (依据 chr1 长度)"""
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
    return L


def read_vcf(vcf_path, snp_pairs):
    """从 VCF 提取训练 SNP 位点的基因型矩阵 (支持 .vcf / .vcf.gz / .vcf.zip)"""
    import zipfile
    snp_target = {pos: name for name, pos in snp_pairs}

    samples = None
    found = {}   # name -> 基因型数组

    # 打开文件句柄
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

    contigs = {}    # 染色体长度 (来自 ##contig)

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
            pos = int(fields[1])
            key = (chrom, pos)
            if key in snp_target:
                name = snp_target[key]
                gts = [fields[9 + i].split(":")[0] for i in range(len(samples))]
                found[name] = np.array([encode_gt(g) for g in gts], dtype=np.float32)
    finally:
        fh.close()

    if samples is None:
        raise ValueError("VCF 无 #CHROM 表头, 文件格式错误")

    # 参考基因组校验 (放在解析后, 以便错误信息能提示具体长度)
    if contigs:
        check_reference_genome(contigs)

    mat = np.array([found[name] for name, _ in snp_pairs], dtype=np.float32).T
    n_missing_snp = sum(1 for name, _ in snp_pairs
                        if np.isnan(found[name]).all())
    print(f"  VCF 样本数: {len(samples)}")
    print(f"  训练 SNP {len(snp_pairs)} 个: 命中 {len(snp_pairs)-n_missing_snp} 个, "
          f"缺失 {n_missing_snp} 个 ({n_missing_snp/len(snp_pairs)*100:.1f}%, "
          f"将由训练预处理器填充)")
    miss_frac = n_missing_snp / len(snp_pairs)
    if miss_frac > MISSING_SNP_ERROR:
        raise ValueError(
            f"{miss_frac*100:.1f}% 的训练位点缺失, 输入 VCF 与训练位点集合几乎不重叠。"
            f"请确认: ① 参考基因组为 Wm82.gnm2; ② variant calling 使用相同流程。")
    if miss_frac > 0.5:
        print("  [警告] 超过一半的训练位点缺失, 请确认位点集合与参考基因组是否正确")
    return pd.DataFrame(mat, index=samples, columns=[n for n, _ in snp_pairs])


def read_matrix(csv_path, snp_names):
    """CSV 矩阵输入 (兼容旧格式); 缺失位点统一置 NaN, 由预处理器填充"""
    geno = pd.read_csv(csv_path, index_col=0)
    missing = set(snp_names) - set(geno.columns)
    extra = set(geno.columns) - set(snp_names)
    if missing:
        print(f"  [警告] 缺失 {len(missing)} 个 SNP (将由训练预处理器填充)")
        for s in missing:
            geno[s] = np.nan
    if extra:
        print(f"  [提示] 输入含 {len(extra)} 个训练集之外的 SNP, 已忽略")
    return geno[snp_names]


def main():
    if len(sys.argv) < 2:
        print("用法: python predict_physic.py <新品种.vcf[.gz] | 新品种.csv>")
        sys.exit(1)

    input_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else "predictions_physic.csv"

    snp_pairs = load_snp_list()
    snp_names = [n for n, _ in snp_pairs]

    # ---- 1. 读取基因型 (自动识别格式) ----
    print("=" * 50)
    print(f"1. 加载新品种基因型: {input_path}")
    if input_path.endswith((".vcf", ".vcf.gz", ".vcf.zip", ".zip")):
        geno = read_vcf(input_path, snp_pairs)
    else:
        geno = read_matrix(input_path, snp_names)
        print(f"  {geno.shape[0]} 个品种 × {geno.shape[1]} 个 SNP")
    print(f"  SNP 已对齐: {geno.shape[1]} 个")

    # ---- 2. 逐性状预测 ----
    print(f"\n2. 预测 {len(TRAITS)} 个性状...")
    cur_md5 = snp_list_md5()
    results = {"品种": geno.index.tolist()}
    for trait in TRAITS:
        try:
            model, imputer, scaler = load_trait(trait, expected_md5=cur_md5)
            X = geno.values.astype(np.float32)
            X = imputer.transform(X)
            X = scaler.transform(X)
            pred = model.predict(X)
            results[trait] = np.round(pred, 2)
            print(f"  {trait:8s} ✓  范围 [{pred.min():.2f}, {pred.max():.2f}]")
        except FileNotFoundError as e:
            print(f"  {trait:8s} ⊘  跳过 ({e})")

    # ---- 3. 输出 ----
    df = pd.DataFrame(results)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n3. 预测完成: {out_path}")
    print(df.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
