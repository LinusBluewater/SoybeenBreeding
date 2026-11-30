"""GUI 冒烟测试: 用 streamlit.testing 验证各页面渲染无异常"""
from streamlit.testing.v1 import AppTest

PAGES = ["系统状态", "性状预测", "亲本设计", "GWAS", "模型训练"]

at = AppTest.from_file("app.py", default_timeout=120)
at.run()
assert not at.exception, f"首页异常: {at.exception}"
print(f"[OK] {PAGES[0]}")

for page in PAGES[1:]:
    at.sidebar.radio[0].set_value(page)
    at.run()
    if at.exception:
        print(f"[FAIL] {page}: {at.exception}")
    else:
        print(f"[OK] {page}")

# 预测页交互: 使用服务器路径输入一个小 CSV 并点击预测
at.sidebar.radio[0].set_value("性状预测")
at.run()
# 选择"服务器路径"模式
at.main.radio[0].set_value("服务器路径").run()
at.main.text_input[0].set_value("tmp_test/test.csv").run()
btns = [b for b in at.main.button if "预测" in b.label]
if btns:
    btns[0].click().run()
    if at.exception:
        print(f"[FAIL] 预测执行: {at.exception}")
    else:
        print(f"[OK] 预测执行 (dataframe 数: {len(at.dataframe)})")
else:
    print("[跳过] 未找到预测按钮")

print("GUI 冒烟测试结束")
