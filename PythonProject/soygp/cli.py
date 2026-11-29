"""命令行入口: python -m soygp <command>"""
import os
import re
import sys
import argparse
import numpy as np
import pandas as pd

from . import __version__
from .config import Config, TRAITS, DEFAULT_WEIGHTS
from .genotype import load_snp_list, load_genotypes
from .phenotype import load_multi_year
from .modeling import fit_and_save, load_model, file_md5
from .predicting import predict_traits
from .breeding import design_crosses
from . import gwas as gwas_mod


def _parse_weights(items):
    if not items:
        return DEFAULT_WEIGHTS.copy()
    w = {}
    for item in items:
        k, v = item.split("=")
        w[k.strip()] = float(v)
    return w


def _align(geno, pheno):
    """基因型样本名 AAF0001-W -> 数字品种号, 与表型对齐 (每号取首个样本)

    返回的基因型 DataFrame 索引统一为品种号, 与表型索引一致。
    """
    nums = geno.index.str.extract(r"\D*(\d+)", expand=False).astype(int).values
    first = {}
    for i, n in enumerate(nums):
        first.setdefault(int(n), i)
    rows = [(n, first[n]) for n in pheno.index if n in first]
    idx = [r[1] for r in rows]
    valid = [r[0] for r in rows]

    geno_a = geno.iloc[idx].copy()
    geno_a.index = valid
    return geno_a, pheno.loc[valid]


# ====================== 子命令 ======================

def cmd_info(args):
    cfg = Config()
    print(f"soygp v{__version__}")
    print(f"性状: {', '.join(TRAITS)}")
    print(f"模型目录: {cfg.models_dir}")
    print(f"SNP 列表: {cfg.snp_list}"
          + (f" ({len(load_snp_list(cfg.snp_list))} 个)" if os.path.exists(cfg.snp_list) else " (缺失)"))
    print("\n模型状态:")
    print(f"  {'性状':10s} {'CV r':>7s} {'alpha':>7s} {'n_train':>8s}  {'训练时间':20s}")
    for t in TRAITS:
        path = cfg.model_path(t)
        if not os.path.exists(path):
            print(f"  {t:10s} {'--':>7s}  (未训练)")
            continue
        try:
            _, _, _, meta = load_model(t, cfg, verbose=False)
            cv_r = meta.get("cv_r")
            alpha = meta.get("alpha")
            n = meta.get("n_train")
            ts = meta.get("trained_at", "-")
            print(f"  {t:10s} {cv_r:>7.3f} " if cv_r is not None
                  else f"  {t:10s} {'--':>7s} ", end="")
            print(f"{alpha:>7d} " if alpha is not None else f"{'--':>7s} ", end="")
            print(f"{n:>8d}  {ts:20s}" if n is not None else f"{'--':>8s}  {ts:20s}")
        except Exception as e:
            print(f"  {t:10s} 加载失败: {e}")


def cmd_predict(args):
    cfg = Config(models_dir=args.models_dir) if args.models_dir else Config()
    traits = args.traits or TRAITS
    df = predict_traits(args.input, cfg, traits=traits, with_ci=args.ci)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"\n结果已保存: {args.output}")
    print(df.head(8).to_string(index=False))


def cmd_train(args):
    cfg = Config()
    if args.models_dir:
        cfg.models_dir = args.models_dir
    if args.prep_dir:
        cfg.prep_dir = args.prep_dir
    cfg.ensure_dirs()

    print(f"[1/3] 读取基因型: {args.geno}")
    geno = pd.read_csv(args.geno, index_col=0)
    print(f"  {geno.shape[0]} 样本 × {geno.shape[1]} SNP")

    snp_str = "\n".join(geno.columns)
    os.makedirs(os.path.dirname(cfg.snp_list) or ".", exist_ok=True)
    with open(cfg.snp_list, "w") as f:
        f.write(snp_str)
    snp_md5 = file_md5(cfg.snp_list)
    print(f"  SNP 列表已保存, 指纹 {snp_md5[:8]}")

    print(f"\n[2/3] 读取表型 (多年考种表)")
    pheno = load_multi_year(cfg.pheno_sources)
    print(f"  {pheno.shape[0]} 品种 × {pheno.shape[1]} 性状")

    geno_a, pheno_a = _align(geno, pheno)
    print(f"  对齐后: {len(pheno_a)} 品种")

    print(f"\n[3/3] 训练 {len(args.traits)} 个性状")
    summary = []
    for t in args.traits:
        if t not in pheno_a.columns:
            print(f"  {t}: 表型缺失, 跳过")
            continue
        y_df = pheno_a[t].dropna()
        if len(y_df) < 50:
            print(f"  {t}: 样本不足 ({len(y_df)}), 跳过")
            continue
        X = geno_a.loc[y_df.index].values.astype(np.float32)
        res = fit_and_save(t, X, y_df.values.astype(np.float32), cfg, snp_md5)
        summary.append({"性状": t, **res})
        print(f"  {t}: n={res['n']}, CV r={res['CV_r']:.4f}, alpha={res['alpha']}")

    if summary:
        sdf = pd.DataFrame(summary)
        out = os.path.join(cfg.models_dir, "final_summary.csv")
        sdf.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"\n训练汇总: {out}")


def cmd_gwas(args):
    cfg = Config()
    if args.tassel:
        cfg.tassel_script = args.tassel
    cfg.ensure_dirs()

    print(f"[1/3] 读取基因型: {args.geno}")
    geno = pd.read_csv(args.geno, index_col=0)
    print(f"  {geno.shape[0]} 样本 × {geno.shape[1]} SNP")

    print("[2/3] 读取表型")
    pheno = load_multi_year(cfg.pheno_sources)
    _, pheno_a = _align(geno, pheno)
    print(f"  {pheno_a.shape[0]} 品种 × {pheno_a.shape[1]} 性状")

    if args.prepare_only:
        os.makedirs(cfg.gwas_dir, exist_ok=True)
        gwas_mod.write_hapmap(geno, os.path.join(cfg.gwas_dir, "gwas.hmp.txt"))
        gwas_mod.write_trait_file(pheno_a, geno,
                                  os.path.join(cfg.gwas_dir, "gwas_trait.txt"))
        print("仅生成输入文件 (TASSEL 未运行)")
        return

    print("[3/3] 运行 TASSEL MLM")
    sig = gwas_mod.run_pipeline(geno, pheno_a, cfg, fdr=args.fdr)
    print(f"  完成, 显著位点 {len(sig)} 个")


def cmd_design(args):
    cfg = Config()
    weights = _parse_weights(args.weights)
    out = args.output or os.path.join(cfg.out_dir, "recommended_crosses.csv")
    design_crosses(args.geno, cfg, weights=weights, top_n=args.top,
                   out_path=out)


# ====================== 入口 ======================

def build_parser():
    p = argparse.ArgumentParser(
        prog="soygp", description="大豆基因组育种辅助系统")
    p.add_argument("--version", action="version", version=f"soygp {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    # info
    s = sub.add_parser("info", help="查看模型与数据状态")
    s.set_defaults(func=cmd_info)

    # predict
    s = sub.add_parser("predict", help="基因型 -> 性状预测")
    s.add_argument("-i", "--input", required=True,
                   help="新品种基因型 (VCF/.vcf.gz/.vcf.zip 或矩阵 CSV)")
    s.add_argument("-o", "--output", default="predictions.csv")
    s.add_argument("--traits", nargs="+", default=None)
    s.add_argument("--ci", action="store_true", help="输出 95% 预测区间")
    s.add_argument("--models-dir", default=None)
    s.set_defaults(func=cmd_predict)

    # train
    s = sub.add_parser("train", help="用考种表训练/更新模型")
    s.add_argument("--geno", default=Config().geno_csv)
    s.add_argument("--traits", nargs="+", default=TRAITS)
    s.add_argument("--models-dir", default=None)
    s.add_argument("--prep-dir", default=None)
    s.set_defaults(func=cmd_train)

    # gwas
    s = sub.add_parser("gwas", help="TASSEL MLM 关联分析")
    s.add_argument("--geno", default=Config().geno_csv)
    s.add_argument("--tassel", default=None, help="run_pipeline.pl 或 .bat 路径")
    s.add_argument("--fdr", type=float, default=0.05)
    s.add_argument("--prepare-only", action="store_true",
                   help="只生成 TASSEL 输入文件, 不运行")
    s.set_defaults(func=cmd_gwas)

    # design
    s = sub.add_parser("design", help="推荐杂交亲本组合")
    s.add_argument("--geno", default=Config().geno_csv)
    s.add_argument("-w", "--weights", nargs="+", default=None,
                   help="性状权重, 如 单株粒重=0.4 荚数=0.3")
    s.add_argument("--top", type=int, default=10)
    s.add_argument("-o", "--output", default=None)
    s.set_defaults(func=cmd_design)

    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except FileNotFoundError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
