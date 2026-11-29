"""验证 predict_physic.py 的三项修复:
  1. 染色体命名兼容 (Chr01 / chr1 / 1)
  2. 参考基因组校验 (gnm1 与错误长度均应报错)
  3. VCF/CSV 缺失位点处理一致 + 缺失比例保护
"""
import os
import subprocess
import numpy as np
import pandas as pd

PY = "python"
os.makedirs("tmp_test", exist_ok=True)

# ---------- 单元测试: normalize_chrom ----------
from predict_physic import normalize_chrom
cases = {"1": 1, "chr1": 1, "Chr01": 1, "chr20": 20, "SCAFFOLD_21": None, "": None}
ok = all(normalize_chrom(k) == v for k, v in cases.items())
print(f"[单元测试] normalize_chrom: {'✅ 通过' if ok else '❌ 失败'}")

# ---------- 用例 1: CSV ----------
geno = pd.read_csv("data/geno_600.csv", index_col=0)
geno.head(5).to_csv("tmp_test/test.csv")

# ---------- 用例 2: 合成的 Chr01 命名 VCF (从训练 SNP 列表构造) ----------
snp_names = [l.strip() for l in open("outputs/final_snp_list.txt") if l.strip()][:20000]
with open("tmp_test/test_chr01.vcf", "w") as out:
    out.write("##fileformat=VCFv4.2\n")
    out.write("##contig=<ID=Chr01,length=56831553>\n")
    out.write("##contig=<ID=Chr02,length=48576548>\n")
    out.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\n")
    rng = np.random.default_rng(0)
    for s in snp_names:
        ch, pos = s.replace("chr", "").split("_")
        gt1 = ["0/0", "0/1", "1/1"][rng.integers(0, 3)]
        gt2 = ["0/0", "0/1", "1/1"][rng.integers(0, 3)]
        out.write(f"Chr{int(ch):02d}\t{pos}\t.\tA\tC\t.\t.\t.\tGT\t{gt1}\t{gt2}\n")

# ---------- 用例 3: gnm1 基因组 (应报错) ----------
with open("tmp_test/test_gnm1.vcf", "w") as out:
    out.write("##fileformat=VCFv4.2\n")
    out.write("##contig=<ID=1,length=55916000>\n")   # gnm1
    out.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n")
    out.write("1\t742\t.\tC\tG\t.\t.\t.\tGT\t0/1\n")

# ---------- 用例 4: 位点几乎不重叠 (应报错) ----------
with open("tmp_test/test_nomatch.vcf", "w") as out:
    out.write("##fileformat=VCFv4.2\n")
    out.write("##contig=<ID=1,length=56831553>\n")
    out.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n")
    for p in range(500, 500 + 200):
        out.write(f"1\t{p}\t.\tA\tC\t.\t.\t.\tGT\t0/1\n")


def run(name, args, expect_ok=True):
    print(f"\n{'=' * 58}\n[用例] {name}\n{'=' * 58}")
    r = subprocess.run([PY, "predict_physic.py"] + args,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (r.stdout or "").strip()
    print(out[:900])
    if r.returncode != 0:
        err_lines = [l for l in (r.stderr or "").strip().splitlines()
                     if "Error" in l or "错误" in l or "不匹配" in l or "缺失" in l]
        last = err_lines[-1] if err_lines else (r.stderr or "").strip().splitlines()[-1]
        print("[捕获的错误]", last[:300])
    passed = (r.returncode == 0) == expect_ok
    print(f"退出码={r.returncode} → {'✅ 符合预期' if passed else '❌ 不符合预期'}")
    return passed


r1 = run("CSV 输入", ["tmp_test/test.csv", "tmp_test/o1.csv"])
r2 = run("合成的 Chr01 命名 VCF (3000位点)", ["tmp_test/test_chr01.vcf", "tmp_test/o2.csv"])
r3 = run("gnm1 参考基因组 (应拒绝)", ["tmp_test/test_gnm1.vcf", "tmp_test/o3.csv"], expect_ok=False)
r4 = run("位点几乎不重叠 (应拒绝)", ["tmp_test/test_nomatch.vcf", "tmp_test/o4.csv"], expect_ok=False)

print("\n" + "=" * 58)
print("总结:")
print(f"  normalize_chrom 单元测试 : {'✅' if ok else '❌'}")
print(f"  CSV 输入                 : {'✅' if r1 else '❌'}")
print(f"  Chr01 命名 VCF           : {'✅' if r2 else '❌'}")
print(f"  gnm1 拦截                : {'✅' if r3 else '❌'}")
print(f"  位点不匹配拦截            : {'✅' if r4 else '❌'}")
