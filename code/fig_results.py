"""读取实验结果，画收敛曲线、箱线图、SVM 热力图上的逐轮收缩图，并输出 LaTeX 表格。"""
import sys, os, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from style import plt, METHOD_STYLE, STAGE_C
from matplotlib.patches import Rectangle
import problems as P

RES = os.path.join(HERE, "..", "results"); FIG = os.path.join(HERE, "..", "figures")
MAIN = ["SeqUD-CD", "GP-EI", "TPE", "UD-oneshot", "Random", "Grid"]
ABL = ["SeqUD-CD", "SeqUD-MD", "SeqRand", "Random"]
ORDER = ["SeqUD-CD", "SeqUD-MD", "SeqRand", "UD-oneshot", "GP-EI", "TPE", "Random", "Grid"]


def load(kind):
    with open(os.path.join(RES, f"{kind}.pkl"), "rb") as fh:
        return pickle.load(fh)


def group(recs, prob):
    out = {}
    for r in recs:
        if r["problem"] == prob:
            out.setdefault(r["method"], []).append(r)
    return out


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf")); fig.savefig(os.path.join(FIG, name + ".png")); plt.close(fig)


def curves(ax, G, methods, transform, T):
    for m in methods:
        if m not in G:
            continue
        st = METHOD_STYLE[m]
        Y = np.array([transform(np.maximum.accumulate(r["y"])) for r in G[m]])
        x = np.arange(1, Y.shape[1] + 1)
        med = np.median(Y, 0)
        ax.plot(x, med, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
        if len(Y) > 1:
            ax.fill_between(x, np.percentile(Y, 25, 0), np.percentile(Y, 75, 0), color=st["color"], alpha=0.12, lw=0)
    ax.set_xlim(1, T)


def boxes(ax, vals, methods, ylabel):
    data = [vals[m] for m in methods]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=True,
                    medianprops=dict(color="#222222", lw=1.4), flierprops=dict(ms=3, mec="#999999"))
    for patch, m in zip(bp["boxes"], methods):
        patch.set_facecolor(METHOD_STYLE[m]["color"]); patch.set_alpha(0.55); patch.set_edgecolor("#444444")
    for i, m in enumerate(methods):
        v = vals[m]
        ax.scatter(np.full(len(v), i + 1) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)), v,
                   s=8, color="#333333", alpha=0.5, zorder=3)
    ax.set_xticks(range(1, len(methods) + 1))
    short = {"SeqUD-CD": "SeqUD-CD", "SeqUD-MD": "SeqUD-MD", "SeqRand": "SeqRand", "UD-oneshot": "一次性UD",
             "GP-EI": "GP-EI", "TPE": "TPE", "Random": "随机", "Grid": "网格"}
    ax.set_xticklabels([short[m] for m in methods], rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel(ylabel)


# ------------------------------------------------------------------ 测试函数
def funcs():
    recs = load("func")
    names = list(P.TEST_FUNCS)
    table = {}
    for which, methods, fname in [("main", MAIN, "fig_func_conv"), ("abl", ABL, "fig_func_ablation")]:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        for ax, name in zip(axes, names):
            f, s, fmax, T, n = P.TEST_FUNCS[name]
            G = group(recs, name)
            curves(ax, G, methods, lambda y: np.log10(np.maximum(fmax - y, 1e-8)), T)
            for k in range(1, 20):           # 阶段分界线
                if k * n < T:
                    ax.axvline(k * n, color="#bbbbbb", lw=0.6, ls=":")
            ax.set_title(f"{name}（s = {s}，T = {T}）", loc="left")
            ax.set_xlabel("已评价点数"); ax.set_ylabel(r"$\log_{10}$(遗憾值)")
        h, l = axes[0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0, 1, 0.88))
        fig.legend(h, l, loc="upper center", ncol=len(methods), bbox_to_anchor=(0.5, 1.0))
        save(fig, fname)
    # 箱线图 + 表
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
    for ax, name in zip(axes, names):
        f, s, fmax, T, n = P.TEST_FUNCS[name]
        G = group(recs, name)
        vals = {m: np.log10(np.maximum(fmax - np.array([r["y"].max() for r in G[m]]), 1e-8)) for m in ORDER}
        boxes(ax, vals, ORDER, r"$\log_{10}$(最终遗憾值)")
        ax.set_title(name, loc="left")
        table[name] = {m: (fmax - np.array([r["y"].max() for r in G[m]])) for m in ORDER}
    fig.tight_layout()
    save(fig, "fig_func_box")
    return table


# ------------------------------------------------------------------ 超参数优化
def hpo():
    recs = load("hpo")
    out = {}
    # 收敛曲线
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
    for ax, (name, ylab) in zip(axes, [("SVM-digits", "交叉验证准确率（当前最优）"),
                                         ("HGB-cancer", "交叉验证负对数损失（当前最优）")]):
        cls, T, n = P.HPO_TASKS[name]
        G = group(recs, name)
        curves(ax, G, MAIN, lambda y: y, T)
        for k in range(1, 10):
            if k * n < T:
                ax.axvline(k * n, color="#bbbbbb", lw=0.6, ls=":")
        ax.set_title(name, loc="left"); ax.set_xlabel("已评价点数"); ax.set_ylabel(ylab)
        allbest = np.array([r["y"].max() for m in G for r in G[m]])
        lo = np.percentile(allbest, 2)
        ax.set_ylim(lo - 0.6 * (allbest.max() - lo), allbest.max() + 0.15 * (allbest.max() - lo))
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.legend(h, l, loc="upper center", ncol=len(MAIN), bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig_hpo_conv")
    # 箱线图：最终 CV 指标与测试集准确率
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2))
    for row, name in enumerate(["SVM-digits", "HGB-cancer"]):
        G = group(recs, name)
        cv = {m: np.array([r["y"].max() for r in G[m]]) for m in ORDER}
        te = {m: np.array([r["test"] for r in G[m]]) for m in ORDER}
        tm = {m: np.array([r["time"] for r in G[m]]) for m in ORDER}
        boxes(axes[row, 0], cv, ORDER, "最终交叉验证" + ("准确率" if row == 0 else "负对数损失"))
        boxes(axes[row, 1], te, ORDER, "测试集准确率")
        axes[row, 0].set_title(f"{name}：搜索目标", loc="left")
        axes[row, 1].set_title(f"{name}：最优配置在测试集上的表现", loc="left")
        out[name] = dict(cv=cv, test=te, time=tm)
    fig.tight_layout()
    save(fig, "fig_hpo_box")
    return out


def svm_stages():
    """SVM 热力图 + SeqUD 的逐轮收缩（第一次重复）。"""
    recs = load("hpo")
    Z = np.load(os.path.join(RES, "svm_heatmap.npy"))      # Z[i,j]: i 对应 C，j 对应 gamma
    k = Z.shape[0]
    task = P.SVMDigits
    lo, hi = task.lo, task.hi
    ext = [lo[0], hi[0], lo[1], hi[1]]
    r = sorted([r for r in recs if r["problem"] == "SVM-digits" and r["method"] == "SeqUD-CD"],
               key=lambda r: r["seed"])[0]
    X = lo + (hi - lo) * r["X"]; st = r["stage"]; nst = st.max()
    show = min(nst, 4)
    fig, axes = plt.subplots(1, show, figsize=(3.6 * show + 0.8, 3.7))
    for j in range(1, show + 1):
        ax = axes[j - 1]
        im = ax.imshow(Z.T, origin="lower", extent=ext, aspect="auto", cmap="Blues", vmin=0.85, vmax=Z.max())
        for jj in range(1, j + 1):
            blo, bhi = r["boxes"][jj - 1]
            a = lo + (hi - lo) * blo; b = lo + (hi - lo) * bhi
            ax.add_patch(Rectangle(a, *(b - a), fill=False, ec=STAGE_C[jj], lw=2 if jj == j else 1,
                                   ls="-" if jj == j else "--"))
            m = st == jj
            ax.scatter(X[m, 0], X[m, 1], s=28 if jj == j else 14, color=STAGE_C[jj], edgecolor="white",
                       lw=0.7, zorder=3, alpha=1 if jj == j else 0.6)
        best = r["y"][st <= j].max()
        ax.set_title(f"第 {j} 阶段（累计 {(st<=j).sum()} 点）", loc="left")
        ax.text(0.02, 0.02, f"当前最优准确率 {best:.4f}", transform=ax.transAxes, fontsize=8.5,
                bbox=dict(fc="white", ec="none", alpha=0.85))
        ax.set_xlabel(task.labels[0]); ax.grid(False)
        if j == 1:
            ax.set_ylabel(task.labels[1])
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("5 折交叉验证准确率（<0.85 截断）")
    save(fig, "fig_svm_stages")
    # 再画一张全局热力图 + 各方法撒点对比（第一次重复）
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, m in zip(axes, ["SeqUD-CD", "GP-EI", "Random", "Grid"]):
        rr = sorted([q for q in recs if q["problem"] == "SVM-digits" and q["method"] == m], key=lambda q: q["seed"])[0]
        XX = lo + (hi - lo) * rr["X"]
        ax.imshow(Z.T, origin="lower", extent=ext, aspect="auto", cmap="Blues", vmin=0.85, vmax=Z.max())
        ax.scatter(XX[:, 0], XX[:, 1], s=18, color=METHOD_STYLE[m]["color"], edgecolor="white", lw=0.6, zorder=3)
        i = int(np.argmax(rr["y"]))
        ax.scatter(XX[i, 0], XX[i, 1], marker="*", s=160, color="#f2a600", edgecolor="#222222", lw=0.7, zorder=4)
        ax.set_title(f"{METHOD_STYLE[m]['label']}：最优 {rr['y'].max():.4f}", loc="left", fontsize=10)
        ax.set_xlabel(task.labels[0]); ax.grid(False)
    axes[0].set_ylabel(task.labels[1])
    fig.tight_layout()
    save(fig, "fig_svm_methods")
    return Z


def latex_tables(ft, ht):
    lines = []
    lines.append("% 由 fig_results.py 生成：测试函数最终遗憾值 均值(标准差)")
    names = list(ft)
    lines.append(r"\begin{tabular}{l" + "c" * len(names) + "}\\toprule")
    lines.append("方法 & " + " & ".join(names) + r"\\\midrule")
    for m in ORDER:
        cells = []
        for nm in names:
            v = ft[nm][m]
            best_m = min(ORDER, key=lambda q: np.mean(ft[nm][q]))
            c = f"{np.mean(v):.3g} ({np.std(v):.2g})" if len(v) > 1 else f"{np.mean(v):.3g}"
            cells.append(r"\textbf{" + c + "}" if m == best_m else c)
        lines.append(METHOD_STYLE[m]["label"] + " & " + " & ".join(cells) + r"\\")
    lines.append(r"\bottomrule\end{tabular}")
    open(os.path.join(RES, "table_funcs.tex"), "w").write("\n".join(lines))
    L = ["% 由 fig_results.py 生成：HPO 结果"]
    L.append(r"\begin{tabular}{lcccccc}\toprule")
    L.append(r"& \multicolumn{3}{c}{SVM-digits} & \multicolumn{3}{c}{HGB-cancer}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}")
    L.append(r"方法 & CV 准确率 & 测试准确率 & 用时(s) & CV 负对数损失 & 测试准确率 & 用时(s)\\\midrule")
    for m in ORDER:
        row = [METHOD_STYLE[m]["label"]]
        for nm in ["SVM-digits", "HGB-cancer"]:
            d = ht[nm]
            bestcv = max(ORDER, key=lambda q: np.mean(d["cv"][q]))
            cv = d["cv"][m]; te = d["test"][m]; tm = d["time"][m]
            c = f"{np.mean(cv):.4f} ({np.std(cv):.4f})" if len(cv) > 1 else f"{np.mean(cv):.4f}"
            row.append(r"\textbf{" + c + "}" if m == bestcv else c)
            row.append(f"{np.mean(te):.4f} ({np.std(te):.4f})" if len(te) > 1 else f"{np.mean(te):.4f}")
            row.append(f"{np.mean(tm):.0f}")
        L.append(" & ".join(row) + r"\\")
    L.append(r"\bottomrule\end{tabular}")
    open(os.path.join(RES, "table_hpo.tex"), "w").write("\n".join(L))


def summary_text(ft, ht):
    """打印便于写论文的数字摘要。"""
    for nm, d in ft.items():
        print("==", nm)
        for m in ORDER:
            v = d[m]; print(f"  {m:11s} mean={np.mean(v):.4g} median={np.median(v):.4g} sd={np.std(v):.3g} n={len(v)}")
    for nm, d in (ht or {}).items():
        print("==", nm)
        for m in ORDER:
            print(f"  {m:11s} cv={np.mean(d['cv'][m]):.4f}±{np.std(d['cv'][m]):.4f} "
                  f"med={np.median(d['cv'][m]):.4f} test={np.mean(d['test'][m]):.4f}±{np.std(d['test'][m]):.4f} "
                  f"time={np.mean(d['time'][m]):.0f}s")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    ft = funcs() if what in ("funcs", "all") else None
    ht = None
    if what in ("hpo", "all"):
        ht = hpo(); svm_stages()
    if ft and ht:
        latex_tables(ft, ht)
    summary_text(ft or {}, ht)
