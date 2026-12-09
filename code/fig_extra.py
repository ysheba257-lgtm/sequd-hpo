"""补充的可视化：
  fig_cd_vs_n     不同设计的 CD 随点数 n 的变化
  fig_overhead    各方法在测试函数上的算法开销
  fig_rank        8 种方法在 5 个问题上的平均排名热力图
  fig_hgb_pairs   SeqUD 在 HGB 任务 4 维空间中的两两投影（按阶段着色）
  fig_svm_surface SVM 交叉验证准确率的三维曲面
  fig_stage_gain  SeqUD 各阶段带来的提升（最优值首次出现在第几阶段）
"""
import sys, os, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from style import plt, PAL, METHOD_STYLE, STAGE_C
import sequd as S
from matplotlib.ticker import FuncFormatter, NullFormatter
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")
import problems as P
from scipy.stats import qmc, rankdata

RES = os.path.join(HERE, "..", "results"); FIG = os.path.join(HERE, "..", "figures")
ORDER = ["SeqUD-CD", "SeqUD-MD", "SeqRand", "UD-oneshot", "GP-EI", "TPE", "Random", "Grid"]
SHORT = {"SeqUD-CD": "SeqUD-CD", "SeqUD-MD": "SeqUD-MD", "SeqRand": "SeqRand", "UD-oneshot": "一次性UD",
         "GP-EI": "GP-EI", "TPE": "TPE", "Random": "随机搜索", "Grid": "网格搜索"}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf")); fig.savefig(os.path.join(FIG, name + ".png")); plt.close(fig)


def load(kind):
    with open(os.path.join(RES, f"{kind}.pkl"), "rb") as fh:
        return pickle.load(fh)


def fig_cd_vs_n():
    ns = [8, 12, 16, 20, 25, 30, 40]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, s in zip(axes, [2, 5]):
        rows = {"随机设计": [], "拉丁超立方体": [], "均匀设计（门限接受）": []}
        for n in ns:
            rows["随机设计"].append(np.mean([S.discrepancy(np.random.default_rng(r).random((n, s))) for r in range(50)]))
            rows["拉丁超立方体"].append(np.mean([S.discrepancy(qmc.LatinHypercube(s, seed=r).random(n)) for r in range(50)]))
            rows["均匀设计（门限接受）"].append(S.discrepancy(S.uniform_design(n, s, rng=1, m_outer=30, m_inner=60)))
        for (lab, v), c, mk in zip(rows.items(), ["#888888", PAL[3], PAL[0]], ["o", "s", "D"]):
            ax.plot(ns, v, marker=mk, color=c, lw=2, ms=6, label=lab)
            ax.text(ns[-1] + 0.8, v[-1], lab, va="center", fontsize=9, color="#333333")
        ax.set_yscale("log"); ax.set_xlim(6, 54)
        ax.yaxis.set_major_formatter(PLAIN); ax.yaxis.set_minor_formatter(PLAIN)
        ax.tick_params(axis="y", which="minor", labelsize=7.5)
        ax.set_xlabel("点数 n"); ax.set_ylabel("CD（对数刻度）")
        ax.set_title(f"s = {s} 维", loc="left")
    fig.tight_layout()
    save(fig, "fig_cd_vs_n")


def fig_overhead():
    R = load("func")
    probs = list(P.TEST_FUNCS)
    meths = ["SeqUD-CD", "SeqUD-MD", "UD-oneshot", "GP-EI", "TPE", "Random"]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    w = 0.13
    for k, m in enumerate(meths):
        v = [np.mean([r["time"] for r in R if r["problem"] == p and r["method"] == m]) for p in probs]
        x = np.arange(len(probs)) + (k - (len(meths) - 1) / 2) * w
        ax.bar(x, v, width=w * 0.88, color=METHOD_STYLE[m]["color"], label=METHOD_STYLE[m]["label"])
        for xi, vi in zip(x, v):
            if m in ("SeqUD-CD", "GP-EI"):
                ax.text(xi, vi * 1.15, f"{vi:.1f}", ha="center", fontsize=8, color="#333333")
    ax.set_yscale("log"); ax.set_xticks(range(len(probs))); ax.set_xticklabels(probs)
    ax.set_ylabel("单次运行耗时（秒，对数刻度）")
    ax.legend(ncol=3, fontsize=8.5, loc="upper left")
    ax.set_ylim(0.005, 200)
    ax.yaxis.set_major_formatter(PLAIN); ax.yaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout()
    save(fig, "fig_overhead")


def fig_rank():
    F = load("func"); H = load("hpo")
    probs = [(p, F) for p in P.TEST_FUNCS] + [(p, H) for p in P.HPO_TASKS]
    M = np.zeros((len(ORDER), len(probs)))
    for j, (p, R) in enumerate(probs):
        means = [np.mean([r["y"].max() for r in R if r["problem"] == p and r["method"] == m]) for m in ORDER]
        M[:, j] = rankdata(-np.array(means))            # 1 = 最好
    avg = M.mean(1)
    idx = np.argsort(avg)
    M2 = np.column_stack([M[idx], avg[idx]])
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    im = ax.imshow(M2, cmap="Blues_r", vmin=1, vmax=8, aspect="auto")
    for i in range(M2.shape[0]):
        for j in range(M2.shape[1]):
            v = M2[i, j]
            ax.text(j, i, f"{v:.1f}" if j == M2.shape[1] - 1 else f"{v:.0f}", ha="center", va="center",
                    fontsize=9.5, color="white" if v < 3.5 else "#222222", fontweight="bold" if j == M2.shape[1] - 1 else None)
    ax.set_yticks(range(len(ORDER))); ax.set_yticklabels([SHORT[ORDER[i]] for i in idx])
    ax.set_xticks(range(M2.shape[1])); ax.set_xticklabels([p for p, _ in probs] + ["平均排名"], rotation=20, ha="right")
    ax.axvline(len(probs) - 0.5, color="white", lw=3)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("排名（1 = 最好）")
    fig.tight_layout()
    save(fig, "fig_rank")
    return dict(zip([ORDER[i] for i in idx], avg[idx]))


def fig_hgb_pairs():
    H = load("hpo")
    r = sorted([q for q in H if q["problem"] == "HGB-cancer" and q["method"] == "SeqUD-CD"], key=lambda q: q["seed"])[0]
    task = P.HGBCancer
    Z = task.lo + (task.hi - task.lo) * r["X"]; st = r["stage"]
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
    for ax, (a, b) in zip(axes.ravel(), pairs):
        for j in range(1, st.max() + 1):
            m = st == j
            ax.scatter(Z[m, a], Z[m, b], s=22 + 6 * j, color=STAGE_C[j - 1], edgecolor="white", lw=0.7,
                       label=f"第 {j} 阶段", zorder=2 + j)
        i = int(np.argmax(r["y"]))
        ax.scatter(Z[i, a], Z[i, b], marker="*", s=200, color="#f2a600", edgecolor="#222222", lw=0.8, zorder=10)
        ax.set_xlabel(task.labels[a]); ax.set_ylabel(task.labels[b])
        ax.set_xlim(task.lo[a], task.hi[a]); ax.set_ylim(task.lo[b], task.hi[b])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.legend(h, l, loc="upper center", ncol=len(l))
    save(fig, "fig_hgb_pairs")


def fig_svm_surface():
    Z = np.load(os.path.join(RES, "svm_heatmap.npy"))
    k = Z.shape[0]; t = P.SVMDigits
    g0 = t.lo[0] + (t.hi[0] - t.lo[0]) * (np.arange(k) + 0.5) / k
    g1 = t.lo[1] + (t.hi[1] - t.lo[1]) * (np.arange(k) + 0.5) / k
    from scipy.ndimage import zoom
    Z = np.clip(zoom(Z, 3, order=1), 0.9, None)
    k = Z.shape[0]
    g0 = t.lo[0] + (t.hi[0] - t.lo[0]) * (np.arange(k) + 0.5) / k
    g1 = t.lo[1] + (t.hi[1] - t.lo[1]) * (np.arange(k) + 0.5) / k
    A, B = np.meshgrid(g0, g1, indexing="ij")
    fig = plt.figure(figsize=(7.5, 5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(A, B, Z, cmap="Blues", linewidth=0, antialiased=True, rcount=k, ccount=k, vmin=0.88)
    ax.set_zlim(0.9, 0.99)
    ax.set_xlabel(t.labels[0]); ax.set_ylabel(t.labels[1]); ax.set_zlabel("交叉验证准确率（<0.9 截断）")
    ax.view_init(elev=28, azim=-128)
    i, j = np.unravel_index(Z.argmax(), Z.shape)
    ax.scatter([g0[i]], [g1[j]], [Z[i, j] + 0.01], marker="*", s=160, color="#f2a600", edgecolor="#222", zorder=10)
    fig.tight_layout()
    save(fig, "fig_svm_surface")


def fig_stage_gain():
    """SeqUD (CD) 与 SeqRand：每次重复的最终最优点出现在第几阶段，以及各阶段的平均遗憾值。"""
    F = load("func")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, (p, (f, s, fmax, T, n)) in zip(axes, P.TEST_FUNCS.items()):
        for m, off in [("SeqUD-CD", -0.18), ("SeqRand", 0.18)]:
            rs = [r for r in F if r["problem"] == p and r["method"] == m]
            nst = max(r["stage"].max() for r in rs)
            vals = []
            for j in range(1, nst + 1):
                vals.append([np.log10(max(fmax - r["y"][r["stage"] <= j].max(), 1e-8)) for r in rs])
            pos = np.arange(1, nst + 1) + off
            bp = ax.boxplot(vals, positions=pos, widths=0.32, patch_artist=True, showfliers=False,
                            medianprops=dict(color="#222", lw=1.2))
            for b in bp["boxes"]:
                b.set_facecolor(METHOD_STYLE[m]["color"]); b.set_alpha(0.6)
            ax.plot(pos, [np.median(v) for v in vals], color=METHOD_STYLE[m]["color"], lw=1.5,
                    label=METHOD_STYLE[m]["label"])
        ax.set_xticks(range(1, nst + 1)); ax.set_xticklabels([f"{j}" for j in range(1, nst + 1)])
        ax.set_xlabel("阶段"); ax.set_ylabel(r"该阶段结束时 $\log_{10}$ 遗憾值")
        ax.set_title(p, loc="left")
    axes[0].legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig_stage_gain")


if __name__ == "__main__":
    fig_cd_vs_n(); fig_overhead(); print(fig_rank()); fig_hgb_pairs(); fig_svm_surface(); fig_stage_gain()
