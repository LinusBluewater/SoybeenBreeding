"""路径与性状配置"""
import os
from dataclasses import dataclass, field


TRAITS = ["百粒重", "荚数", "粒数", "单株粒重", "株高", "节数"]

# 默认育种目标权重: 产量 + 品质均衡
DEFAULT_WEIGHTS = {"百粒重": 0.3, "单株粒重": 0.3, "荚数": 0.2, "粒数": 0.2}

# 三年考种表: (文件, sheet, 表头行, id列, 性状->列名[, 品系映射文件])
# 2023 年用"品系"编号, 需通过映射表(品系->AAF测序编号)换算为品种数字编号
YEAR_SOURCES = [
    ("PhysicData/2022潍坊农科院考种表-给计算机.xlsx", "840份大豆品种", 0,
     "种植编号",
     {"荚数": "单株荚数", "粒数": "粒数", "百粒重": "百粒重g",
      "单株粒重": "单株粒重g", "株高": "株高cm", "节数": "主茎节数"}),
    ("PhysicData/2023年潍坊农科院考种-给计算机.xlsx", "栽培种", 0,
     "品系",
     {"荚数": "荚数", "粒数": "粒数", "百粒重": "百粒重",
      "单株粒重": "单株粒重", "株高": "株高", "节数": "节数"},
     "PhysicData/2023潍坊农科院对应.xlsx"),
    ("PhysicData/2024年潍坊农科院考种-给计算机.xlsx", "山大栽培", 1,
     "种植编号",
     {"荚数": "单株荚数", "粒数": "粒数", "百粒重": "百粒重",
      "单株粒重": "单株粒重", "株高": "株高", "节数": "主茎节数"}),
]


@dataclass
class Config:
    """项目路径配置 (默认相对项目根目录)"""
    # 模型与产物
    models_dir: str = "outputs/models"
    prep_dir: str = "outputs/preprocessors"
    snp_list: str = "outputs/final_snp_list.txt"
    out_dir: str = "outputs"

    # 默认数据
    geno_csv: str = "data/geno_600.csv"
    pheno_sources: list = field(default_factory=lambda: list(YEAR_SOURCES))

    # GWAS
    tassel_script: str = "../Tassel5/run_pipeline.pl"
    gwas_dir: str = "outputs/tassel_gwas"

    # 训练超参
    alphas: tuple = (1000, 5000, 10000, 50000)
    n_folds: int = 5
    seed: int = 42

    def __post_init__(self):
        """支持 SOYGP_HOME 环境变量: 指定安装目录, 使相对路径基于该目录

        绿色安装包启动时会设置 SOYGP_HOME=安装目录, 从而不依赖当前工作目录。
        """
        base = os.environ.get("SOYGP_HOME")
        if not base:
            return
        for attr in ("models_dir", "prep_dir", "snp_list", "out_dir",
                     "geno_csv", "gwas_dir"):
            v = getattr(self, attr)
            if v and not os.path.isabs(v):
                setattr(self, attr, os.path.join(base, v))

    def ensure_dirs(self):
        for d in (self.models_dir, self.prep_dir, self.out_dir):
            os.makedirs(d, exist_ok=True)

    def model_path(self, trait):
        return os.path.join(self.models_dir, f"final_{trait}.pkl")

    def prep_path(self, trait):
        return os.path.join(self.prep_dir, f"final_{trait}.pkl")
