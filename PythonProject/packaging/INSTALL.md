# soygp 安装说明

大豆基因组育种辅助系统 v1.0.0
基因组预测（6 性状）· GWAS · 杂交亲本推荐

---

## 系统要求

| 项 | 要求 |
|---|---|
| 操作系统 | Windows 10/11、Linux、macOS |
| Python | 3.10 或更高（安装时勾选 "Add Python to PATH"） |
| 磁盘 | 约 1 GB（含依赖） |
| 内存 | 建议 8 GB 以上 |

> 预训练模型已内置，**安装后无需联网**即可预测。

---

## 方式一：绿色版（推荐，解压即用）

1. 解压 `soygp-1.0.0-portable.zip` 到任意目录（路径不要含中文空格更稳妥）
2. **安装依赖**（仅首次）：
   - Windows：双击 `install.bat`
   - Linux/macOS：`bash install.sh`
     （若提示 Permission denied，先执行 `chmod +x *.sh`）
3. **启动图形界面**（二选一）：
   - **桌面窗口**（推荐，无需浏览器）：
     - Windows：双击 `start_desktop.bat`
     - Linux/macOS：`bash start_desktop.sh`
   - **浏览器模式**：
     - Windows：双击 `start.bat` → http://localhost:8501
     - Linux/macOS：`bash start.sh` → http://localhost:8501
4. **命令行使用**：
   - Windows：`soygp.bat info`
   - Linux/macOS：`bash soygp.sh info`

---

## 方式二：pip 安装（开发者）

```bash
pip install soygp-1.0.0-py3-none-any.whl
soygp info
```

图形界面需额外安装 streamlit：

```bash
pip install streamlit==1.39.1 pyarrow==15.0.2
cd <soygp 安装包目录>
streamlit run app.py
```

> CLI 默认在**当前目录**下查找 `outputs/` 模型与 `data/` 数据。
> 可通过环境变量 `SOYGP_HOME=<安装目录>` 指定。

---

## 快速验证

```bash
# 查看模型状态（应显示 6 个性状 CV r = 0.57~0.80）
soygp info

# 用内置示例基因型预测
soygp predict -i 示例.csv -o 结果.csv
```

---

## 数据要求

**预测输入**
- VCF（比对到 **Wm82.gnm2**）或基因型矩阵 CSV（列名 `chr1_742`，值 0/1/2）
- 系统自动校验参考基因组版本与位点覆盖率

**训练**（可选，需自备数据）
- 基因型矩阵 CSV（`data/geno_600.csv` 格式）
- 考种表 xlsx（列映射见 `soygp/config.py`）

---

## 常见问题

| 问题 | 处理 |
|---|---|
| `install.bat` 提示找不到 python | 重装 Python 并勾选 Add to PATH，或在"应用执行别名"中关闭 python 占位程序 |
| 浏览器打不开页面 | 确认终端无报错；尝试 `http://127.0.0.1:8501`；端口被占用时 `set PORT=8600` 后重启 |
| 预测报"参考基因组不匹配" | VCF 需重新比对到 Wm82.gnm2（gnm1 会被拒绝） |
| 预测报"位点缺失超过90%" | 检查 variant calling 流程是否与训练数据一致 |
| Linux 报 GLIBCXX 缺失 | 使用绿色包（自带 venv）或 `export LD_LIBRARY_PATH=$VIRTUAL_ENV/lib` |

---

## 目录说明

```
soygp-1.0.0/
├── app.py                  图形界面
├── soygp/                  软件包
├── outputs/models/         预训练模型 (6 个性状)
├── outputs/preprocessors/  预处理 (缺失填充 + 标准化)
├── outputs/final_snp_list.txt  训练位点清单
├── outputs/tassel_gwas/    GWAS 显著位点
├── PhysicData/             考种表 (训练用)
├── install.* / start.* / soygp.*   安装、启动、命令行
└── SOFTWARE.md             完整功能说明
```
