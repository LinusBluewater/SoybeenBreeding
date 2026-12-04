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
    """Linux 下预加载较新的 libstdc++ (解决 GLIBCXX_3.4.29 缺失)

    背景:
      - 部分 conda 环境的 activate 脚本不设置 LD_LIBRARY_PATH;
      - venv 由 conda python 创建时 (绿色包), sys.prefix 指向 venv,
        其 lib 目录没有 libstdc++, 而 sklearn/scipy 的 wheel 需要较新版本。
    策略: 依次尝试 CONDA_PREFIX / base_prefix / sys.prefix 下的
         libstdc++.so.6, 以 RTLD_GLOBAL 预加载。仅 Linux 生效。
    """
    import os
    import sys
    if sys.platform != "linux":
        return

    candidates = []
    for prefix in (os.environ.get("CONDA_PREFIX"),
                   getattr(sys, "base_prefix", None),
                   sys.prefix):
        if prefix:
            p = os.path.join(prefix, "lib", "libstdc++.so.6")
            if os.path.exists(p) and p not in candidates:
                candidates.append(p)

    if not candidates:
        return

    import ctypes
    for lib in candidates:
        try:
            ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
            break
        except OSError:
            continue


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
