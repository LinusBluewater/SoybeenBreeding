# soygp —— 大豆基因组育种辅助系统（软件使用说明）

版本 1.0.0 ｜ 对应课题：2025LZGC002-4（研究内容 2：基因型-表型预测模型及多基因聚合育种平台）

---

## 一、功能总览

| 功能 | 命令行 | 图形界面 |
|---|---|---|
| 状态检查 | `soygp info` | 「系统状态」页 |
| 性状预测 | `soygp predict` | 「性状预测」页（上传 VCF/CSV） |
| 模型训练 | `soygp train` | 「模型训练」页 |
| 关联分析 | `soygp gwas` | 「GWAS」页 |
| 亲本设计 | `soygp design` | 「亲本设计」页（滑块调权重） |

性状：`百粒重、荚数、粒数、单株粒重、株高、节数`

---

## 一·B 图形界面（推荐给非编程用户）

### 启动

```bash
# 桌面窗口模式 (无需浏览器, 需 pywebview)
python desktop.py               # 或打包版: start_desktop.bat / start_desktop.sh
python desktop.py --browser     # 强制使用浏览器

# 浏览器模式 (服务器推荐)
# Linux / macOS
./run_gui.sh                    # 默认 http://localhost:8501
PORT=8600 ./run_gui.sh          # 自定义端口

# Windows
conda activate soygp
run_gui.bat

# 或直接
streamlit run app.py
```

**服务器上部署**（浏览器访问）：

```bash
./run_gui.sh          # 监听 0.0.0.0:8501
# 本地浏览器打开 http://<服务器IP>:8501
# 或者在本地建隧道: ssh -L 8501:localhost:8501 myserver
```

### 页面

| 页面 | 功能 |
|---|---|
| **系统状态** | 模型 CV r / alpha / 样本数 / 训练时间；显著位点数 |
| **性状预测** | 上传 VCF 或 CSV → 6 性状预测表（可勾选 95% 区间）→ 下载 CSV；附预测分布图 |
| **亲本设计** | 6 个性状权重滑块 → Top-N 推荐组合表 → 散点图（后代期望 vs 互补性）→ 下载 |
| **GWAS** | 查看现有显著位点；生成 TASSEL 输入（无需 Java）；或完整运行 MLM |
| **模型训练** | 选择基因型与性状 → 重新训练 → 展示 CV 汇总 |

依赖：`pip install "streamlit>=1.30"`（或 `pip install -e ".[gui]"`）

---

## 二、安装

```bash
# 方式 1: 在项目目录内直接运行（无需安装）
python -m soygp --help

# 方式 2: 安装为命令行工具
pip install -e .
soygp --help
```

依赖：见 `pyproject.toml` / `environment.yaml`
（核心：numpy, pandas, scikit-learn==1.7.2, statsmodels, openpyxl；
 图形界面：streamlit；GWAS 另需 Java + TASSEL5；XGBoost 可选）

---

## 三、命令详解

### 1. `soygp info` — 状态检查

```bash
python -m soygp info
```

输出模型 CV r、alpha、样本数、训练时间，以及 SNP 列表状态。

---

### 2. `soygp predict` — 性状预测（核心功能）

```bash
# VCF 输入（推荐，重测序标准输出，支持 .vcf / .vcf.gz / .vcf.zip）
python -m soygp predict -i 新品种.vcf.gz -o 预测结果.csv

# 基因型矩阵 CSV 输入
python -m soygp predict -i 新品种.csv -o 预测结果.csv

# 指定性状 + 输出 95% 预测区间
python -m soygp predict -i 新品种.vcf --traits 百粒重 单株粒重 --ci -o out.csv
```

**输入要求**
- 参考基因组 **Wm82.gnm2**（自动校验 chr1 长度，gnm1/其它版本会直接报错）
- 染色体名兼容 `1` / `chr1` / `Chr01`
- 位点缺失 >90% 时报错；其余缺失由训练预处理器填充并报告比例
- CSV 模式列名如 `chr1_742`

**输出**
```
品种, 百粒重, 荚数, 粒数, 单株粒重, 株高, 节数
[--ci 时追加: 百粒重_低, 百粒重_高, ...]
```

---

### 3. `soygp train` — 训练/更新模型

```bash
python -m soygp train                          # 用默认数据（data/geno_600.csv + 三年考种表(2022/2023/2024)）
python -m soygp train --traits 百粒重 荚数      # 只训练指定性状
python -m soygp train --geno 其他基因型.csv
```

**流程**：读取基因型 → 写 SNP 列表并计算指纹 → 读取多年考种表（3×IQR 清洗，品种级均值）
→ 与基因型按品种号对齐 → 5 折 CV 选 alpha → 全量训练 → 保存模型/预处理器/汇总

**输出**：`outputs/models/final_{性状}.pkl`（含 CV 指标、残差标准差、SNP 指纹）、
`outputs/preprocessors/final_{性状}.pkl`、`outputs/models/final_summary.csv`、`outputs/final_snp_list.txt`

---

### 4. `soygp gwas` — 关联分析

```bash
python -m soygp gwas --prepare-only          # 只生成 TASSEL 输入文件（无需 Java）
python -m soygp gwas                         # 完整运行 kinship + MLM
python -m soygp gwas --tassel ../Tassel5/run_pipeline.pl
```

**流程**：基因型→Hapmap（0/1/2→A/R/C）→ 表型文件（`<Trait>` 表头，缺失 -999）
→ TASSEL Kinship → MLM（P3D 压缩）→ 解析结果并做 FDR 校正

**输出**：`outputs/tassel_gwas/mlm_significant_snps.csv`（性状/染色体/位置/p/FDR/R²/加性效应）
该文件会被 `design` 自动读取，用于给互补性中的 GWAS 验证位点加权 ×2。

> 注意：TASSEL 不支持中文性状名，内部已使用英文名（podnum/seednum/seedwt/plantwt/height/nodenum）。

---

### 5. `soygp design` — 杂交亲本推荐

```bash
# 默认：产量+品质均衡
python -m soygp design --top 10

# 自定义育种目标权重
python -m soygp design -w 单株粒重=0.4 荚数=0.3 粒数=0.3 --top 5

# 指定候选亲本基因型（与训练同格式的矩阵）
python -m soygp design --geno data/geno_600.csv -o 推荐组合.csv
```

**算法**：① 选择指数（性状 z-score 加权，0~100）
② 关键位点互补性（各性状 |β| 前 5% 并集，GWAS 显著位点权重×2）
③ 遗传距离（VanRaden G 矩阵，防近交）
④ 综合得分 = 后代期望 × (1+互补性) × (1+距离/4)

**输出**：`输出路径.csv`（亲本A/亲本B/双方育种值/后代期望/互补性/遗传距离/综合得分）

---

## 四、当前模型性能

| 性状 | CV r | 样本数 |
|---|---|---|
| 百粒重 | 0.796 | 417 |
| 株高 | 0.655 | 417 |
| 荚数 | 0.644 | 417 |
| 节数 | 0.618 | 417 |
| 单株粒重 | 0.611 | 417 |
| 粒数 | 0.600 | 417 |

- 验证方式：按品种 5 折交叉验证（无数据泄漏）；表型为三年（2022/2023/2024）按年标准化均值
- 基准测试（SoyNAM）：阴性对照 r≈0；达到理论上限 √h² 的 85~86%

---

## 五、数据与限制

**输入数据要求**
- 基因型：VCF（比对 Wm82.gnm2）或矩阵 CSV（列名 chrX_pos，0/1/2）
- 安装包内置默认候选基因型 `data/geno_600.csv`（426 品种），可在界面选择「使用现有数据」
- 表型：考种表 xlsx（列映射见 `soygp/config.py` 的 `YEAR_SOURCES`）

**已知限制**
1. 预测用于**筛选与选亲本**，不适合精确预测具体环境产量（r=0.57~0.80，遗传力决定上限）
2. 单位口径：考种表「单株粒重」约为单株理论值（粒数×百粒重/100）的 4~5 倍，疑似多株合计；不影响 r 与排序
3. 2023 年数据已通过映射表（品系→测序编号）纳入，三年合并时按年 z-score 标准化
4. 模型对「新品种盲测」尚无验证，后续需田间试验确认

---

## 六、目录结构

```
app.py                  图形界面 (streamlit run app.py)
run_gui.sh / .bat       图形界面启动脚本
soygp/                  软件包
├── config.py           路径/性状/权重配置
├── genotype.py         VCF/CSV 读取, 染色体归一化, 参考基因组校验
├── phenotype.py        考种表读取, IQR 清洗, 多年合并
├── blup.py             BLUP 育种值提取 (MixedLM)
├── modeling.py         训练/CV/保存/加载 (元数据+指纹+不确定性)
├── predicting.py       预测与置信区间
├── breeding.py         选择指数/互补性/遗传距离/亲本推荐
├── gwas.py             TASSEL 封装 + FDR 解析
└── cli.py              命令行入口

outputs/models/         final_{性状}.pkl + final_summary.csv
outputs/preprocessors/  final_{性状}.pkl
outputs/final_snp_list.txt   训练位点清单 (50,009)
outputs/tassel_gwas/          GWAS 输入与结果
```

---

## 七、典型工作流

```bash
# 1) 检查模型是否就绪
python -m soygp info

# 2) 有新测序材料 → 预测
python -m soygp predict -i 新种质.vcf.gz -o 新种质预测.csv --ci

# 3) 有新考种数据 → 更新模型
python -m soygp train

# 4) 更新关联分析
python -m soygp gwas

# 5) 设计杂交组合
python -m soygp design --top 10
```

---

## 九、打包与分发

### 构建发布包

```bash
./packaging/build_release.sh              # 产物在 dist/
INCLUDE_DATA=0 ./packaging/build_release.sh   # 不打包考种表
```

产物：

| 文件 | 说明 | 大小 |
|---|---|---|
| `dist/soygp-1.0.0-portable.zip` | 绿色版：含代码+模型+安装/启动脚本 | ~4 MB |
| `dist/soygp-1.0.0-py3-none-any.whl` | pip 安装包（不含模型） | ~20 KB |

### 用户安装（绿色版）

1. 解压 zip
2. `install.bat`（Windows）或 `./install.sh`（Linux/macOS）安装依赖（仅首次）
3. `start.bat` / `./start.sh` 启动图形界面
4. `soygp.bat info` / `./soygp.sh info` 使用命令行

绿色包通过 `SOYGP_HOME` 环境变量定位模型，与当前工作目录无关。

### 高级：单文件可执行程序

`packaging/soygp.spec`（PyInstaller）与 `packaging/soygp_launcher.py` 提供单文件打包模板：

```bash
pip install pyinstaller
pyinstaller packaging/soygp.spec --noconfirm
```

> 体积 300MB+ 且首次启动慢；一般分发推荐绿色版 zip。
> Windows 安装向导可用 Inno Setup 包装绿色版目录。
