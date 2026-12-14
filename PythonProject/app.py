"""
soygp 图形化界面 (Streamlit)

启动:
    streamlit run app.py
    # 服务器上: streamlit run app.py --server.address 0.0.0.0 --server.port 8501
    # 本地浏览器访问: http://<服务器IP>:8501  (或 ssh -L 8501:localhost:8501)

页面: 系统状态 / 性状预测 / 亲本设计 / GWAS / 模型训练
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 必须在 sklearn/pandas 之前导入 soygp (内部会预加载 conda 环境的 libstdc++)
from soygp import __version__  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from soygp.config import Config, TRAITS, DEFAULT_WEIGHTS
from soygp.genotype import load_snp_list
from soygp.modeling import load_model
from soygp.predicting import predict_traits
from soygp.breeding import design_crosses
from soygp import gwas as gwas_mod

st.set_page_config(page_title="soygp 大豆育种辅助系统",
                   page_icon="🌱", layout="wide")

CFG = Config()


# ====================== 工具 ======================

@st.cache_data(ttl=60)
def model_status():
    rows = []
    for t in TRAITS:
        if not os.path.exists(CFG.model_path(t)):
            rows.append({"性状": t, "CV r": None, "alpha": None,
                         "样本数": None, "训练时间": None})
            continue
        try:
            _, _, _, meta = load_model(t, CFG, verbose=False)
            rows.append({"性状": t,
                         "CV r": meta.get("cv_r"),
                         "alpha": meta.get("alpha"),
                         "样本数": meta.get("n_train"),
                         "训练时间": meta.get("trained_at", "-")})
        except Exception as e:
            rows.append({"性状": t, "CV r": None, "alpha": None,
                         "样本数": None, "训练时间": f"加载失败: {e}"})
    return pd.DataFrame(rows)


def save_upload(uploaded) -> str:
    """把上传文件写到临时目录, 返回路径"""
    tmpdir = tempfile.mkdtemp(prefix="soygp_")
    path = os.path.join(tmpdir, uploaded.name)
    with open(path, "wb") as f:
        f.write(uploaded.getbuffer())
    return path


def genotype_input(key: str, allow_default: bool = False):
    """统一的基因型输入控件: 上传文件 / 服务器路径 / 默认数据"""
    mode = st.radio("基因型来源", ["上传文件", "服务器路径"]
                    + (["使用现有数据 (data/geno_600.csv)"] if allow_default else []),
                    horizontal=True, key=f"{key}_mode")
    if mode == "上传文件":
        up = st.file_uploader("选择 VCF(.vcf/.vcf.gz/.vcf.zip) 或矩阵 CSV",
                              type=["vcf", "gz", "zip", "csv"], key=f"{key}_file")
        return (save_upload(up), up.name) if up else (None, None)
    if mode == "服务器路径":
        p = st.text_input("服务器上的文件路径", key=f"{key}_path")
        return (p, p) if p else (None, None)
    return (CFG.geno_csv, CFG.geno_csv) if os.path.exists(CFG.geno_csv) else (None, None)


def show_table(df, filename, key):
    st.dataframe(df, use_container_width=True, height=420)
    st.download_button("⬇ 下载结果 CSV",
                       df.to_csv(index=False).encode("utf-8-sig"),
                       file_name=filename, mime="text/csv", key=key)


# ====================== 页面 ======================

def page_status():
    st.header("系统状态")
    st.caption(f"soygp v{__version__}")

    c1, c2, c3 = st.columns(3)
    snp_ok = os.path.exists(CFG.snp_list)
    c1.metric("训练位点", f"{len(load_snp_list(CFG.snp_list)):,}" if snp_ok else "缺失")
    n_models = sum(os.path.exists(CFG.model_path(t)) for t in TRAITS)
    c2.metric("已训练模型", f"{n_models} / {len(TRAITS)}")
    c3.metric("GWAS 显著位点", _sig_count())

    st.subheader("模型指标")
    df = model_status()
    st.dataframe(df, use_container_width=True)

    st.subheader("使用说明")
    st.markdown("""
- **性状预测**：上传新品种 VCF（需比对到 **Wm82.gnm2**），得到 6 个性状预测值
- **亲本设计**：对候选品种做多目标打分，推荐杂交组合
- **GWAS**：调用 TASSEL MLM，生成/更新显著位点表（显著位点会自动用于互补性加权）
- **模型训练**：读取多年考种表重新训练（约 1~2 分钟）
""")


@st.cache_data(ttl=60)
def _sig_count():
    p = os.path.join(CFG.gwas_dir, "mlm_significant_snps.csv")
    if not os.path.exists(p):
        return "未生成"
    try:
        return len(pd.read_csv(p))
    except Exception:
        return "读取失败"


def page_predict():
    st.header("性状预测")
    st.caption("基因型 → 6 个性状预测值。VCF 需比对到 Wm82.gnm2（系统会自动校验）")

    path, name = genotype_input("predict", allow_default=True)
    c1, c2 = st.columns([2, 1])
    with c1:
        traits = st.multiselect("预测性状", TRAITS, default=TRAITS)
    with c2:
        with_ci = st.checkbox("输出 95% 预测区间", value=False)

    if st.button("开始预测", type="primary", disabled=path is None):
        with st.spinner("加载基因型并预测中..."):
            log = st.empty()
            try:
                pred = predict_traits(path, CFG, traits=traits or TRAITS,
                                      with_ci=with_ci, verbose=False)
            except Exception as e:
                st.error(f"预测失败: {e}")
                return
        st.success(f"完成：{len(pred)} 个品种 × {len(traits)} 个性状")
        show_table(pred, "predictions.csv", "dl_pred")

        # 性状分布
        st.subheader("预测值分布")
        cols = st.columns(min(3, len(traits)))
        for i, t in enumerate([t for t in traits if t in pred.columns]):
            with cols[i % len(cols)]:
                st.caption(f"{t}（均值 {pred[t].mean():.2f}）")
                st.bar_chart(_hist(pred[t]), height=180)


def _hist(series, bins=20):
    cnt, edges = np.histogram(series.dropna(), bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    return pd.DataFrame({"数量": cnt}, index=np.round(centers, 1))


def page_design():
    st.header("亲本设计")
    st.caption("多目标打分：育种值 × 互补性 × 遗传距离")

    path, _ = genotype_input("design", allow_default=True)

    st.subheader("育种目标权重（会自动归一化）")
    cols = st.columns(len(TRAITS))
    weights = {}
    for i, t in enumerate(TRAITS):
        weights[t] = cols[i].slider(t, 0.0, 1.0,
                                    float(DEFAULT_WEIGHTS.get(t, 0.0)), 0.05,
                                    key=f"w_{t}")

    c1, c2 = st.columns(2)
    top_n = c1.number_input("推荐组合数", 1, 100, 10)
    adj = c2.number_input("综合得分中互补性/距离的调节系数", 0.0, 2.0, 1.0, 0.1)

    if st.button("生成推荐组合", type="primary", disabled=path is None):
        if sum(weights.values()) <= 0:
            st.warning("请至少给一个性状设置权重")
            return
        with st.spinner("预测育种值 → 计算互补性与遗传距离 → 打分中..."):
            try:
                rec = design_crosses(path, CFG, weights=weights,
                                     top_n=int(top_n), verbose=False)
            except Exception as e:
                st.error(f"设计失败: {e}")
                return
        st.success(f"完成：共评估 {len(rec)} 个推荐组合")
        show_table(rec, "recommended_crosses.csv", "dl_design")

        # 散点: 后代期望 vs 互补性
        st.subheader("组合分布（后代期望 vs 互补性）")
        chart = rec.set_index("亲本A")[["后代期望", "互补性"]]
        st.scatter_chart(chart, x="互补性", y="后代期望", height=320)

        st.info("提示：后代期望 = 双亲育种值均值（数量遗传学公式）；"
                "互补性=关键位点上各执一种等位基因的比例；"
                "遗传距离 2 表示无关个体。")


def page_gwas():
    st.header("GWAS 关联分析")
    st.caption("TASSEL 混合线性模型（亲缘矩阵校正）+ FDR")

    sig_path = os.path.join(CFG.gwas_dir, "mlm_significant_snps.csv")
    if os.path.exists(sig_path):
        st.subheader("现有显著位点")
        sig = pd.read_csv(sig_path)
        st.dataframe(sig, use_container_width=True, height=300)
        st.download_button("⬇ 下载显著位点", sig.to_csv(index=False).encode("utf-8-sig"),
                           "mlm_significant_snps.csv", "text/csv")
        st.bar_chart(sig.groupby("性状").size().rename("显著位点数"))

    st.divider()
    st.subheader("生成 / 运行")

    c1, c2 = st.columns(2)
    prepare_only = c1.checkbox("仅生成 TASSEL 输入文件（不运行）", value=True)
    fdr = c2.number_input("FDR 阈值", 0.01, 0.5, 0.05, 0.01)

    if st.button("生成 GWAS 输入文件", disabled=not prepare_only):
        geno = pd.read_csv(CFG.geno_csv, index_col=0)
        from soygp.phenotype import load_multi_year
        from soygp.cli import _align
        pheno = load_multi_year(CFG.pheno_sources, verbose=False)
        _, pheno_a = _align(geno, pheno)
        os.makedirs(CFG.gwas_dir, exist_ok=True)
        gwas_mod.write_hapmap(geno, os.path.join(CFG.gwas_dir, "gwas.hmp.txt"))
        gwas_mod.write_trait_file(pheno_a, geno,
                                  os.path.join(CFG.gwas_dir, "gwas_trait.txt"))
        st.success("已生成 outputs/tassel_gwas/gwas.hmp.txt 与 gwas_trait.txt")

    if not prepare_only:
        st.warning("完整运行需要 Java + TASSEL，耗时数分钟。建议在终端执行 `python -m soygp gwas`。")
        if st.button("运行完整 MLM", type="primary"):
            geno = pd.read_csv(CFG.geno_csv, index_col=0)
            from soygp.phenotype import load_multi_year
            from soygp.cli import _align
            pheno = load_multi_year(CFG.pheno_sources, verbose=False)
            _, pheno_a = _align(geno, pheno)
            with st.spinner("TASSEL 运行中（可能数分钟）..."):
                try:
                    sig = gwas_mod.run_pipeline(geno, pheno_a, CFG, fdr=float(fdr))
                except Exception as e:
                    st.error(f"GWAS 失败: {e}")
                    return
            st.success(f"完成，显著位点 {len(sig)} 个")
            st.dataframe(sig, use_container_width=True)


def page_train():
    st.header("模型训练")
    st.caption("读取多年考种表 + 基因型，重新训练并覆盖现有模型")

    geno_path = st.text_input("基因型矩阵 CSV", CFG.geno_csv)
    traits = st.multiselect("训练性状", TRAITS, default=TRAITS)
    st.warning("训练会覆盖 outputs/models 下的同名模型，约需 1~2 分钟。")

    if st.button("开始训练", type="primary", disabled=not os.path.exists(geno_path)):
        from soygp.phenotype import load_multi_year
        from soygp.modeling import fit_and_save, snp_list_md5
        from soygp.cli import _align

        with st.spinner("读取数据并训练中..."):
            try:
                geno = pd.read_csv(geno_path, index_col=0)
                os.makedirs(os.path.dirname(CFG.snp_list) or ".", exist_ok=True)
                with open(CFG.snp_list, "w") as f:
                    f.write("\n".join(geno.columns))
                md5 = snp_list_md5(CFG.snp_list)

                pheno = load_multi_year(CFG.pheno_sources, verbose=False)
                geno_a, pheno_a = _align(geno, pheno)

                rows = []
                for t in traits:
                    y = pheno_a[t].dropna() if t in pheno_a.columns else None
                    if y is None or len(y) < 50:
                        st.warning(f"{t}: 样本不足，跳过")
                        continue
                    X = geno_a.loc[y.index].values.astype(np.float32)
                    res = fit_and_save(t, X, y.values.astype(np.float32), CFG, md5)
                    rows.append({"性状": t, **res})
            except Exception as e:
                st.error(f"训练失败: {e}")
                return

        st.success("训练完成")
        if rows:
            df = pd.DataFrame(rows)[["性状", "n", "CV_R2", "CV_r", "alpha"]]
            df.to_csv(os.path.join(CFG.models_dir, "final_summary.csv"),
                      index=False, encoding="utf-8-sig")
            st.dataframe(df, use_container_width=True)
            st.caption("模型已保存到 outputs/models/，可在「系统状态」查看")
            model_status.clear()


# ====================== 导航 ======================

PAGES = {
    "系统状态": page_status,
    "性状预测": page_predict,
    "亲本设计": page_design,
    "GWAS": page_gwas,
    "模型训练": page_train,
}

with st.sidebar:
    st.markdown("## 🌱 soygp")
    st.caption(f"大豆基因组育种辅助系统 v{__version__}")
    choice = st.radio("功能", list(PAGES.keys()), label_visibility="collapsed")
    st.divider()
    st.caption("课题 2025LZGC002-4")
    st.caption("模型精度 r = 0.57~0.80（按品种 5 折 CV）")

PAGES[choice]()
