#!/usr/bin/env bash
# 构建 soygp 发布包 (wheel + 绿色版 zip)
#
# 用法:
#   bash packaging/build_release.sh            # 在项目根目录或任意位置执行
#   INCLUDE_DATA=0 bash packaging/build_release.sh   # 不包含 PhysicData 考种表
#
# 产物:
#   dist/soygp-<ver>-py3-none-any.whl           pip 安装包
#   dist/soygp-<ver>-portable.zip               绿色版 (解压即用)
set -e

PKG_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$PKG_DIR/.." && pwd)"
cd "$ROOT"

VERSION=$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' pyproject.toml | head -1)
[ -z "$VERSION" ] && VERSION="1.0.0"
NAME="soygp-$VERSION"
DIST="$ROOT/dist"
BUILD="$ROOT/build/$NAME"
rm -rf "$BUILD"
mkdir -p "$DIST"

echo "[1/4] 构建 wheel ..."
pip wheel . --no-deps -w "$DIST" >/dev/null
echo "      $(ls "$DIST"/soygp-"$VERSION"-*.whl 2>/dev/null | tail -1)"

echo "[2/4] 组装绿色版目录 ..."
# 必需文件检查 (缺一即中止, 避免打出残缺包)
for f in install.sh start.sh start_desktop.sh soygp.sh          install.bat start.bat start_desktop.bat soygp.bat          requirements.txt INSTALL.md; do
    if [ ! -f "$PKG_DIR/$f" ]; then
        echo "[错误] 缺少必需文件: $PKG_DIR/$f" >&2
        exit 1
    fi
done
mkdir -p "$BUILD"

# 代码
cp -r soygp "$BUILD/"
cp app.py desktop.py pyproject.toml SOFTWARE.md "$BUILD/"
[ -f README.md ] && cp README.md "$BUILD/"

# Windows 批处理: 强制 CRLF
copy_bat() {
    # 去掉已有 \r 再统一加 CRLF
    sed 's/\r$//' "$1" | sed 's/$/\r/' > "$2"
}

# shell 脚本: 强制 LF (从 Windows 检出时可能是 CRLF)
copy_sh() {
    sed 's/\r$//' "$1" > "$2"
    chmod +x "$2"
}

for f in install.sh start.sh start_desktop.sh soygp.sh; do
    [ -f "$PKG_DIR/$f" ] && copy_sh "$PKG_DIR/$f" "$BUILD/$f"
done
for f in install.bat start.bat start_desktop.bat soygp.bat; do
    [ -f "$PKG_DIR/$f" ] && copy_bat "$PKG_DIR/$f" "$BUILD/$f"
done
for f in requirements.txt INSTALL.md; do
    [ -f "$PKG_DIR/$f" ] && cp "$PKG_DIR/$f" "$BUILD/"
done

# 模型与产物
mkdir -p "$BUILD/outputs/models" "$BUILD/outputs/preprocessors" "$BUILD/outputs/tassel_gwas"
cp outputs/models/final_*.pkl "$BUILD/outputs/models/" 2>/dev/null || true
cp outputs/models/final_summary.csv "$BUILD/outputs/models/" 2>/dev/null || true
cp outputs/preprocessors/final_*.pkl "$BUILD/outputs/preprocessors/" 2>/dev/null || true
cp outputs/final_snp_list.txt "$BUILD/outputs/" 2>/dev/null || true
cp outputs/tassel_gwas/mlm_significant_snps.csv "$BUILD/outputs/tassel_gwas/" 2>/dev/null || true

# 考种表 (可选, 训练时需要)
if [ "${INCLUDE_DATA:-1}" != "0" ] && [ -d PhysicData ]; then
    mkdir -p "$BUILD/PhysicData"
    cp PhysicData/*.xlsx "$BUILD/PhysicData/" 2>/dev/null || true
fi

mkdir -p "$BUILD/data"
# 内置默认候选亲本基因型 (426 品种 × 50009 SNP, 压缩后约 5MB)
if [ -f data/geno_600.csv ]; then
    cp data/geno_600.csv "$BUILD/data/"
    echo "      已打包默认基因型: data/geno_600.csv"
fi

echo "[3/4] 打包 zip (保留 .sh 可执行权限) ..."
python - "$BUILD" "$DIST/$NAME-portable.zip" <<'PY'
import os, sys, zipfile

build, out = sys.argv[1], sys.argv[2]
base = os.path.dirname(build)
if os.path.exists(out):
    os.remove(out)

with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(build):
        for f in sorted(files):
            fp = os.path.join(root, f)
            arc = os.path.relpath(fp, base)
            zi = zipfile.ZipInfo.from_file(fp, arc)
            zi.external_attr = ((0o100755 if f.endswith(".sh") else 0o100644) << 16)
            zi.compress_type = zipfile.ZIP_DEFLATED
            with open(fp, "rb") as fh, z.open(zi, "w") as dst:
                dst.write(fh.read())
print(f"      {out}  ({os.path.getsize(out)/1024/1024:.1f} MB)")
PY

echo "[4/4] 校验 zip 完整性 ..."
python - "$DIST/$NAME-portable.zip" <<'PY'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
names = set(z.namelist())
need = ["install.sh", "start.sh", "start_desktop.sh", "soygp.sh",
        "install.bat", "start.bat", "start_desktop.bat", "soygp.bat",
        "requirements.txt", "INSTALL.md", "app.py", "desktop.py",
        "soygp/cli.py", "outputs/final_snp_list.txt"]
missing = [n for n in need if f"soygp-1.0.0/{n}" not in names]
if missing:
    print("[错误] zip 缺少:", missing); sys.exit(1)
print(f"      zip 校验通过 ({len(names)} 个条目)")
PY

echo "[4/4] 完成"
echo
echo "产物:"
ls -lh "$DIST"/soygp-"$VERSION"* | awk '{print "  " $9 "  " $5}'
