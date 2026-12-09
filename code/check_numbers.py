"""从 results/*.pkl 重新计算论文正文中引用的关键数字，便于与论文逐项核对。
用法：python check_numbers.py [结果目录，默认 ../results]"""
import sys, os, pickle, time
import numpy as np
from scipy.stats import mannwhitneyu, rankdata, qmc

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import problems as P
import sequd as S

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results")
F = pickle.load(open(os.path.join(RES, "func.pkl"), "rb"))
H = pickle.load(open(os.path.join(RES, "hpo.pkl"), "rb"))
ORDER = ["SeqUD-CD", "SeqUD-MD", "SeqRand", "UD-oneshot", "GP-EI", "TPE", "Random", "Grid"]


def recs(R, p, m):
    return sorted([r for r in R if r["problem"] == p and r["method"] == m], key=lambda r: r["seed"])


def regret(p, m):
    fmax = P.TEST_FUNCS[p][2]
    return np.array([fmax - r["y"].max() for r in recs(F, p, m)])


def mw(a, b, alt):
    return mannwhitneyu(a, b, alternative=alt).pvalue


print("=" * 20, "4.1 测试函数", "=" * 20)
for p in P.TEST_FUNCS:
    cd, rnd = regret(p, "SeqUD-CD"), regret(p, "Random")
    print(f"{p:24s} SeqUD-CD/随机 平均遗憾值之比 = 1/{rnd.mean() / cd.mean():.1f}, "
          f"单侧 MW p = {mw(cd, rnd, 'less'):.1e}")
for p in P.TEST_FUNCS:
    print(f"{p:24s} SeqUD-CD vs TPE 单侧 MW p = {mw(regret(p, 'SeqUD-CD'), regret(p, 'TPE'), 'less'):.3f}"
          f"  （均值 {regret(p, 'SeqUD-CD').mean():.3f} vs {regret(p, 'TPE').mean():.3f}）")
print("单次运行平均耗时（秒，受硬件影响）：")
for p in P.TEST_FUNCS:
    print(f"  {p:24s}" + "  ".join(f"{m}={np.mean([r['time'] for r in recs(F, p, m)]):.1f}"
                                     for m in ["SeqUD-CD", "GP-EI"]))

print("=" * 20, "4.2 消融（均值 / 90% 分位数，p 值）", "=" * 20)
for p in P.TEST_FUNCS:
    cd = regret(p, "SeqUD-CD")
    row = []
    for m in ["SeqUD-CD", "SeqUD-MD", "SeqRand"]:
        v = regret(p, m)
        s = f"{m}: {v.mean():.3g} / {np.percentile(v, 90):.3g}"
        if m != "SeqUD-CD":
            s += f" (p={mw(cd, v, 'less'):.3f})"
        row.append(s)
    q = np.percentile(regret(p, "SeqRand"), 90) / np.percentile(cd, 90)
    print(f"{p:24s}" + " | ".join(row) + f" | SeqRand/CD 90%分位数之比 = {q:.1f}")

print("=" * 20, "4.3 超参数优化", "=" * 20)
for m in ["SeqUD-CD", "GP-EI", "TPE", "Random"]:
    need = []
    for r in recs(H, "SVM-digits", m):
        hit = np.flatnonzero(r["y"] >= 0.984)
        if len(hit):
            need.append(hit[0] + 1)
    print(f"SVM-digits 达到 0.984：{m:9s} {len(need)}/10 次达到，所需评价次数中位数 "
          f"{np.median(need) if need else float('nan')}")
cvs = {m: np.array([r["y"].max() for r in recs(H, "SVM-digits", m)]) for m in ORDER}
print("SVM-digits 平均 CV 准确率：" + ", ".join(f"{m}={v.mean():.4f}" for m, v in cvs.items()))
hg = {m: np.array([r["y"].max() for r in recs(H, "HGB-cancer", m)]) for m in ORDER}
print("HGB-cancer 平均负对数损失：" + ", ".join(f"{m}={v.mean():.4f}" for m, v in hg.items()))
for m in ["Random", "UD-oneshot", "SeqRand", "GP-EI", "TPE"]:
    print(f"  HGB-cancer SeqUD-CD 优于 {m:10s} 单侧 MW p = {mw(hg['SeqUD-CD'], hg[m], 'greater'):.3f}")
r1 = recs(H, "SVM-digits", "SeqUD-CD")[0]
print(f"SVM 第一次重复：第 1 轮最优准确率 {r1['y'][r1['stage'] == 1].max():.4f}")
for m in ["SeqUD-CD", "GP-EI", "Random"]:
    r = recs(H, "SVM-digits", m)[0]
    print(f"  第一次重复中 {m:9s} 准确率 < 0.9 的试验点比例 = {np.mean(r['y'] < 0.9):.0%}")
Z = np.load(os.path.join(RES, "svm_heatmap.npy"))
print(f"SVM 40x40 网格上的最大交叉验证准确率 = {Z.max():.4f}")

print("=" * 20, "4.4 综合排名（按平均最终目标值）", "=" * 20)
probs = [(p, F) for p in P.TEST_FUNCS] + [(p, H) for p in P.HPO_TASKS]
M = np.zeros((len(ORDER), len(probs)))
for j, (p, R) in enumerate(probs):
    M[:, j] = rankdata(-np.array([np.mean([r["y"].max() for r in recs(R, p, m)]) for m in ORDER]))
for i in np.argsort(M.mean(1)):
    print(f"  {ORDER[i]:11s} 各问题排名 {M[i].astype(int).tolist()}  平均 {M[i].mean():.1f}")

print("=" * 20, "第 2、3 节：均匀设计构造（与 results 无关）", "=" * 20)
for n, s in [(20, 2), (30, 6)]:
    v = [S.aug_ud(np.zeros((0, s)), n, s, q=n, rng=r, m_outer=40, m_inner=60, return_trace=True)[1][-1]
         for r in range(5)]
    lhd = np.mean([S.discrepancy(qmc.LatinHypercube(s, seed=r).random(n)) for r in range(200)])
    print(f"  U_{n}({n}^{s}) 门限接受 5 个种子的最终 CD = {np.round(v, 4).tolist()}，随机 LHD 平均 CD = {lhd:.4f}")
rng = np.random.default_rng(11)
old = np.clip(0.15 + 0.7 * S.uniform_design(5, 2, rng=4) + 0.03 * rng.standard_normal((5, 2)), 0.02, 0.98)
cd_rand = S.discrepancy(np.vstack([old, rng.random((15, 2))]))
cd_ign = S.discrepancy(np.vstack([old, S.uniform_design(15, 2, rng=5)]))
cd_aug = S.discrepancy(np.vstack([old, S.aug_ud(old, 15, 2, rng=6, m_outer=60, m_inner=100)]))
print(f"  扩充示意：随机追加 / 另做均匀设计 / AugUD 的合并 CD = {cd_rand:.4f} / {cd_ign:.4f} / {cd_aug:.4f}"
      f"，倍数 {cd_rand / cd_aug:.1f} 与 {cd_ign / cd_aug:.1f}")
X = np.random.default_rng(0).random((30, 6))
print(f"  CD 与 scipy.stats.qmc.discrepancy 的差 = "
      f"{abs(S.discrepancy(X) - np.sqrt(qmc.discrepancy(X, method='CD'))):.1e}")
D = S._IncDisc(X, "CD"); a, b = np.array([0, 3]), np.array([5, 7])
inc = D.swap_values(a, b, 2)
direct = []
for i, k in zip(a, b):
    Y = X.copy(); Y[i, 2], Y[k, 2] = X[k, 2], X[i, 2]; direct.append(S.cd2_batch(Y))
print(f"  增量计算与直接计算之差 = {np.max(np.abs(inc - direct)):.1e}")
