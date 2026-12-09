"""逐条比较两份实验结果（例如自己重跑的结果与仓库中附带的结果）。
用法：python compare_results.py 目录A 目录B
对每个 (问题, 方法, 种子) 比较全部试验点 X、响应值 y、所得最优配置的测试集准确率；
用时 time 随硬件变化，不参与比较。"""
import sys, os, pickle
import numpy as np

A, B = sys.argv[1], sys.argv[2]
worst = 0.0
for kind in ["func", "hpo"]:
    ra = {(r["problem"], r["method"], r["seed"]): r for r in pickle.load(open(os.path.join(A, kind + ".pkl"), "rb"))}
    rb = {(r["problem"], r["method"], r["seed"]): r for r in pickle.load(open(os.path.join(B, kind + ".pkl"), "rb"))}
    assert ra.keys() == rb.keys(), f"{kind}: 两份结果包含的运行不同"
    same, diff = 0, {}
    for k in ra:
        a, b = ra[k], rb[k]
        keys = ["X", "y", "stage"] + (["test"] if kind == "hpo" else [])
        if all(np.array_equal(a[q], b[q]) for q in keys):
            same += 1
        else:
            d = max(float(np.max(np.abs(np.asarray(a[q], float) - np.asarray(b[q], float))))
                    if np.shape(a[q]) == np.shape(b[q]) else np.inf for q in ["X", "y"])
            diff.setdefault(k[:2], []).append(d)
            worst = max(worst, d)
    print(f"[{kind}] {len(ra)} 次运行中 {same} 次逐位相同")
    for (p, m), ds in sorted(diff.items()):
        print(f"    不同：{p:24s} {m:11s} {len(ds)} 次，最大绝对差 {max(ds):.2e}")
za, zb = np.load(os.path.join(A, "svm_heatmap.npy")), np.load(os.path.join(B, "svm_heatmap.npy"))
print(f"[heatmap] 逐位相同: {np.array_equal(za, zb)}，最大绝对差 {np.max(np.abs(za - zb)):.2e}")
