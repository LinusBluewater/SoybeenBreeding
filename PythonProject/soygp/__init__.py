"""soygp —— 大豆基因组育种辅助系统

功能:
  1. 基因型/表型数据读取与清洗 (VCF / CSV / 考种表)
  2. BLUP 育种值提取
  3. 基因型-表型预测模型训练与预测 (rrBLUP / Ridge)
  4. GWAS (TASSEL MLM 封装)
  5. 育种亲本选择 (选择指数 + 互补性 + 遗传距离)

命令行入口: python -m soygp <command>
"""
__version__ = "1.0.0"

from .config import Config
from .genotype import load_genotypes, load_snp_list
from .predicting import predict_traits
from .breeding import recommend_crosses

__all__ = [
    "Config",
    "load_genotypes",
    "load_snp_list",
    "predict_traits",
    "recommend_crosses",
]
