#!/usr/bin/env bash
# 构建 soygp 发布包 (wheel + 绿色版 zip)
#
# 用法:
#   ./packaging/build_release.sh            # 在项目根目录或任意位置执行
#   INCLUDE_DATA=0 ./packaging/build_release.sh   # 不包含 PhysicData 考种表
#
# 产物:
#   dist/soygp-<ver>-py3-none-any.whl           pip 安装包
#   dist/soygp-<ver>-portable.zip               绿色版 (解压即用)
set -e

PKG_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$PKG_DIR/.." && pwd)"
cd "$ROOT"

VERSION=$(grep -oP '^version\s*=\s*"\K[^"]+' pyproject.toml | head -1)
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
mkdir -p "$BUILD"

# 代码
cp -r soygp "$BUILD/"
cp app.py pyproject.toml SOFTWARE.md "$BUILD/"
[ -f README.md ] && cp README.md "$BUILD/"

# 安装/启动脚本
for f in install.sh start.sh soygp.sh install.bat start.bat soygp.bat requirements.txt INSTALL.md; do
    [ -f "$PKG_DIR/$f" ] && cp "$PKG_DIR/$f" "$BUILD/"
done
chmod +x "$BUILD"/*.sh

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

# 占位目录
mkdir -p "$BUILD/data"

echo "[3/4] 打包 zip ..."
python - "$BUILD" "$DIST/$NAME-portable.zip" <<'PY'
import os, sys, shutil
build, out = sys.argv[1], sys.argv[2]
base = os.path.dirname(build)
if os.path.exists(out):
    os.remove(out)
shutil.make_archive(out[:-4], "zip", base, os.path.basename(build))
print(f"      {out}  ({os.path.getsize(out)/1024/1024:.1f} MB)")
PY

echo "[4/4] 完成"
echo
echo "产物:"
ls -lh "$DIST"/soygp-"$VERSION"* | awk '{print "  " $9 "  " $5}'
