"""示意性质的图：撒点对比、扩充对比、门限接受收敛、SeqUD 在 Branin 上的逐轮收缩。"""
import sys, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from style import plt, PAL, OLD_C, NEW_C, STAGE_C
import sequd as S
import problems as P
from scipy.stats import qmc
from matplotlib.patches import Rectangle

FIG = os.path.join(HERE, "..", "figures"); os.makedirs(FIG, exist_ok=True)


def fmt(X):
    return f"CD = {S.discrepancy(X,'CD'):.4f}\nMD = {S.discrepancy(X,'MD'):.4f}"


def rug(ax, X, c):
    ax.plot(X[:, 0], np.full(len(X), -0.035), "|", color=c, ms=6, mew=1, clip_on=False)
    ax.plot(np.full(len(X), -0.035), X[:, 1], "_", color=c, ms=6, mew=1, clip_on=False)


# ---------------------------------------------------------------- 图 1 撒点对比
def fig_points():
    n = 16
    rng = np.random.default_rng(7)
    g = (np.arange(4) + 0.5) / 4
    grid = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    rand = rng.random((n, 2))
    lhs = qmc.LatinHypercube(2, seed=3).random(n)
    ud = S.uniform_design(n, 2, rng=1, m_outer=60, m_inner=100)
    designs = [("网格设计 4×4", grid), ("随机设计", rand), ("拉丁超立方体 LHD", lhs),
               (r"均匀设计 $U_{16}(16^2)$", ud)]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (t, X), c in zip(axes, designs, ["#555555", "#888888", PAL[3], PAL[0]]):
        ax.scatter(X[:, 0], X[:, 1], s=46, color=c, edgecolor="white", linewidth=1.2, zorder=3)
        rug(ax, X, c)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xticks([0, .5, 1]); ax.set_yticks([0, .5, 1])
        ax.set_title(t)
        ax.set_xlabel(fmt(X).replace("\n", "    "), fontsize=9.5, color="#222222", labelpad=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_points.pdf")); fig.savefig(os.path.join(FIG, "fig_points.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 图 2 扩充对比
def fig_augment():
    rng = np.random.default_rng(11)
    old = S.uniform_design(5, 2, rng=4)                  # 已有 5 个点
    old = 0.15 + 0.7 * old + 0.03 * rng.standard_normal(old.shape)   # 模拟上一轮留下的点（不在网格上）
    old = np.clip(old, 0.02, 0.98)
    n2 = 15
    new_rand = rng.random((n2, 2))
    new_ud_ignore = S.uniform_design(n2, 2, rng=5)       # 不看旧点、单独做一个均匀设计
    new_aug = S.aug_ud(old, n2, 2, rng=6, m_outer=60, m_inner=100)
    cases = [("随机追加", new_rand), ("另做一个均匀设计（忽略旧点）", new_ud_ignore),
             ("AugUD 行扩充（本文）", new_aug)]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0))
    for ax, (t, N) in zip(axes, cases):
        A = np.vstack([old, N])
        ax.scatter(N[:, 0], N[:, 1], s=46, color=NEW_C, edgecolor="white", linewidth=1.2, zorder=3, label="新增点 (15)")
        ax.scatter(old[:, 0], old[:, 1], s=70, marker="s", color=OLD_C, edgecolor="white", linewidth=1.2, zorder=4, label="已有点 (5)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xticks([0, .5, 1]); ax.set_yticks([0, .5, 1])
        ax.set_title(t, loc="left")
        ax.set_xlabel(f"合并 20 点的 CD = {S.discrepancy(A):.4f}", fontsize=10, color="#222222")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(os.path.join(FIG, "fig_augment.pdf")); fig.savefig(os.path.join(FIG, "fig_augment.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 图 3 门限接受法收敛
def fig_ta():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (n, s) in zip(axes, [(20, 2), (30, 6)]):
        for r in range(5):
            _, tr = S.aug_ud(np.zeros((0, s)), n, s, q=n, rng=r, m_outer=40, m_inner=60, return_trace=True)
            ax.plot(tr, color=PAL[0], alpha=0.35 + 0.13 * r, lw=1.4)
        rnd = [S.discrepancy(qmc.LatinHypercube(s, seed=r).random(n)) for r in range(200)]
        ax.axhline(np.mean(rnd), color="#888888", ls=":", lw=1.5)
        ax.text(len(tr) * 0.98, np.mean(rnd), "随机 LHD 的平均 CD", ha="right", va="bottom", fontsize=9, color="#555555")
        ax.set_xscale("symlog", linthresh=10); ax.set_xlim(0, len(tr))
        ax.set_xlabel("迭代次数（内循环，对数刻度）"); ax.set_ylabel("当前最优 CD")
        ax.set_title(rf"$U_{{{n}}}({n}^{s})$：5 个随机种子", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_ta.pdf")); fig.savefig(os.path.join(FIG, "fig_ta.png"))
    plt.close(fig)


# ---------------------------------------------------------------- 图 4 SeqUD 在 Branin 上的逐轮收缩
def fig_branin_stages():
    f = P.branin
    H = S.sequd(f, 2, 50, 15, rng=2026)
    k = 300
    g = (np.arange(k) + 0.5) / k
    Z = np.array([[f(np.array([a, b])) for a in g] for b in g])
    Zl = -np.log10(-Z + 1e-9 + 0.397887 * 0 + 0.0) if False else np.log10(-Z)   # log10(f)
    X = np.array(H.X); st = np.array(H.stage)
    nst = st.max()
    show = min(nst, 4)
    fig, axes = plt.subplots(1, show, figsize=(3.3 * show, 3.5))
    for j in range(1, show + 1):
        ax = axes[j - 1]
        ax.contourf(g, g, Zl, levels=20, cmap="Greys_r", alpha=0.55)
        for jj in range(1, j + 1):
            lo, hi = H.boxes[jj - 1]
            ax.add_patch(Rectangle(lo, *(hi - lo), fill=False, ec=STAGE_C[jj - 1], lw=1.8 if jj == j else 1.0,
                                   ls="-" if jj == j else "--"))
            m = st == jj
            ax.scatter(X[m, 0], X[m, 1], s=30 if jj == j else 18, color=STAGE_C[jj - 1],
                       edgecolor="white", linewidth=0.8, zorder=3, alpha=1 if jj == j else 0.55)
        for xm in [(np.pi + 5) / 15, (-np.pi + 5) / 15, (9.42478 + 5) / 15]:
            pass
        opt = np.array([[(-np.pi + 5) / 15, 12.275 / 15], [(np.pi + 5) / 15, 2.275 / 15], [(9.42478 + 5) / 15, 2.475 / 15]])
        ax.scatter(opt[:, 0], opt[:, 1], marker="*", s=110, color="#f2a600", edgecolor="#333333", linewidth=0.6, zorder=5)
        best = np.max(np.array(H.y)[st <= j])
        ax.set_title(f"第 {j} 阶段（累计 {int((st<=j).sum())} 点）", loc="left")
        ax.text(0.02, 0.02, f"当前最优 f = {-best:.3f}", transform=ax.transAxes, fontsize=8.5,
                bbox=dict(fc="white", ec="none", alpha=0.8))
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.grid(False)
        ax.set_xticks([0, .5, 1]); ax.set_yticks([0, .5, 1])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_branin_stages.pdf")); fig.savefig(os.path.join(FIG, "fig_branin_stages.png"))
    plt.close(fig)
    return H


if __name__ == "__main__":
    fig_points(); fig_augment(); fig_ta(); H = fig_branin_stages()
    print("stages", max(H.stage), "best", max(H.y))
