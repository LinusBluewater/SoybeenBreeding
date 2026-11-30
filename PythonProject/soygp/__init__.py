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


def _ensure_conda_libstdcxx():
    """conda 环境未设置 LD_LIBRARY_PATH 时, 预加载环境内 libstdc++

    背景: 部分 conda 环境的 activate 脚本不设置 LD_LIBRARY_PATH,
    导致 sklearn/scipy 的 .so 链接到系统旧版 libstdc++ (缺 GLIBCXX_3.4.29)。
    这里以 RTLD_GLOBAL 预加载环境内的 libstdc++, 使后续 imports 正常。
    仅 Linux 生效, 加载失败时静默跳过。
    """
    import os
    import sys
    if sys.platform != "linux":
        return
    prefix = os.environ.get("CONDA_PREFIX")
    if not prefix:
        return
    lib = os.path.join(prefix, "lib", "libstdc++.so.6")
    if not os.path.exists(lib):
        return
    try:
        import ctypes
        ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass


_ensure_conda_libstdcxx()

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
