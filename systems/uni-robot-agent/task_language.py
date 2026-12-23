"""打印 LIBERO-PRO 某格的两种任务指令：文件名推出来的（uni-robot-agent 目前用的）和 bddl 文件里 (:language ...) 写的（裁判对应的）。
用法: python task_language.py <LIBERO-PRO 根目录> <suite> <task_index> [--bddl-only]
不导入 libero 包，只用 ast 读任务表，避免加载配置和仿真。"""
import ast, pathlib, re, sys
root, suite, idx = pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
src = (root / "libero/libero/benchmark/libero_suite_task_map.py").read_text()
table = None
for node in ast.parse(src).body:
    if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "libero_task_map" for t in node.targets):
        table = ast.literal_eval(node.value)
name = table[suite][idx]
bddl = root / "libero/libero/bddl_files" / suite / f"{name}.bddl"
text = bddl.read_text()
m = re.search(r"\(:language\s+(.*?)\)", text, re.S)
lang = " ".join(m.group(1).split()) if m else ""
goal = re.search(r"\(:goal(.*?)\)\s*\)\s*$", text, re.S) or re.search(r"\(:goal(.*)", text, re.S)
if "--bddl-only" in sys.argv:
    print(lang)
else:
    print(f"{suite}:{idx}\n  文件名指令: {name.replace('_', ' ')}\n  bddl 指令 : {lang}\n  目标条件  : {' '.join(goal.group(1).split())[:160] if goal else '?'}")
