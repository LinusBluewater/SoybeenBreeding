"""GUI 完整功能测试: 页面渲染 + 四个功能实际执行"""
import time
from streamlit.testing.v1 import AppTest

PAGES = ["系统状态", "性状预测", "亲本设计", "GWAS", "模型训练"]
ok = True


def check(name, fn):
    global ok
    try:
        fn()
        print(f"[PASS] {name}")
    except Exception as e:
        ok = False
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")


# ---------- 1. 页面渲染 ----------
at = AppTest.from_file("app.py", default_timeout=600)
at.run()
if at.exception:
    print(f"[FAIL] 首页: {at.exception}")
    ok = False
else:
    print("[PASS] 系统状态页")

for page in PAGES[1:]:
    at.sidebar.radio[0].set_value(page)
    at.run()
    if at.exception:
        ok = False
        print(f"[FAIL] {page}: {at.exception}")
    else:
        print(f"[PASS] {page} 页渲染")


# ---------- 2. 预测功能 ----------
def test_predict():
    at.sidebar.radio[0].set_value("性状预测")
    at.run()
    at.main.radio[0].set_value("服务器路径").run()
    at.main.text_input[0].set_value("tmp_test/test.csv").run()
    btn = [b for b in at.main.button if "预测" in b.label][0]
    t0 = time.time()
    btn.click().run()
    if at.exception:
        raise RuntimeError(at.exception)
    assert len(at.main.dataframe) >= 1, "无结果表"
    print(f"      耗时 {time.time()-t0:.0f}s, 结果行数 {at.main.dataframe[0].value.shape}")


check("预测功能 (CSV)", test_predict)


# ---------- 3. 亲本设计 ----------
def test_design():
    at.sidebar.radio[0].set_value("亲本设计")
    at.run()
    # 使用默认数据 (第三个选项)
    at.main.radio[0].set_value("使用现有数据 (data/geno_600.csv)").run()
    btn = [b for b in at.main.button if "生成推荐组合" in b.label][0]
    t0 = time.time()
    btn.click().run()
    if at.exception:
        raise RuntimeError(at.exception)
    assert len(at.main.dataframe) >= 1, "无推荐表"
    print(f"      耗时 {time.time()-t0:.0f}s, 结果行数 {at.main.dataframe[0].value.shape}")


check("亲本设计 (默认数据)", test_design)


# ---------- 4. GWAS 输入生成 ----------
def test_gwas_prepare():
    at.sidebar.radio[0].set_value("GWAS")
    at.run()
    btn = [b for b in at.main.button if "生成 GWAS 输入" in b.label][0]
    t0 = time.time()
    btn.click().run()
    if at.exception:
        raise RuntimeError(at.exception)
    print(f"      耗时 {time.time()-t0:.0f}s")


check("GWAS 输入生成", test_gwas_prepare)


# ---------- 5. 模型训练 (单性状, 验证路径) ----------
def test_train_one():
    at.sidebar.radio[0].set_value("模型训练")
    at.run()
    # 只保留一个性状
    ms = at.main.multiselect[0]
    ms.set_value(["节数"]).run()
    btn = [b for b in at.main.button if "开始训练" in b.label][0]
    t0 = time.time()
    btn.click().run()
    if at.exception:
        raise RuntimeError(at.exception)
    print(f"      耗时 {time.time()-t0:.0f}s")


check("模型训练 (单性状)", test_train_one)

print("\n" + ("全部通过 ✅" if ok else "存在失败项 ❌"))
