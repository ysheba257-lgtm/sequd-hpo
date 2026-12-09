"""
序贯均匀设计（SeqUD）及其组成部分的独立实现。

包含：
  * 中心化偏差 CD 与混合偏差 MD（课件 5.3 节）的批量计算；
  * 基于门限接受法（课件 5.6 节）的均匀设计 / 扩充均匀设计构造 AugUD
    （课件 5.8 节“行扩充”；Yang & Zhang 2021, Algorithm 1）；
  * SeqUD 序贯框架：子空间缩放 + 行扩充（Yang & Zhang 2021, Algorithm 2）；
  * 对照方法：随机扩充的 SeqRand、一次性均匀设计、随机搜索、网格搜索、
    高斯过程贝叶斯优化 (GP-EI)、TPE (optuna)。

所有方法都在单位超立方体 [0,1]^s 上“最大化”目标函数 f。
"""
import numpy as np

# ---------------------------------------------------------------------------
# 1. 偏差（均匀性度量）
# ---------------------------------------------------------------------------

def cd2_batch(X):
    """中心化 L2 偏差的平方。X 形状 (B, n, s) 或 (n, s)。"""
    X = np.asarray(X, dtype=float)
    single = X.ndim == 2
    if single:
        X = X[None]
    B, n, s = X.shape
    z = np.abs(X - 0.5)
    t1 = (13.0 / 12.0) ** s
    t2 = np.prod(1 + 0.5 * z - 0.5 * z ** 2, axis=2).sum(axis=1) * 2.0 / n
    diff = np.abs(X[:, :, None, :] - X[:, None, :, :])
    t3 = np.prod(1 + 0.5 * z[:, :, None, :] + 0.5 * z[:, None, :, :] - 0.5 * diff,
                 axis=3).sum(axis=(1, 2)) / n ** 2
    out = t1 - t2 + t3
    return out[0] if single else out


def md2_batch(X):
    """混合偏差 (Zhou, Fang & Ning 2013) 的平方。"""
    X = np.asarray(X, dtype=float)
    single = X.ndim == 2
    if single:
        X = X[None]
    B, n, s = X.shape
    z = np.abs(X - 0.5)
    t1 = (19.0 / 12.0) ** s
    t2 = np.prod(5.0 / 3 - 0.25 * z - 0.25 * z ** 2, axis=2).sum(axis=1) * 2.0 / n
    diff = np.abs(X[:, :, None, :] - X[:, None, :, :])
    t3 = np.prod(15.0 / 8 - 0.25 * z[:, :, None, :] - 0.25 * z[:, None, :, :]
                 - 0.75 * diff + 0.5 * diff ** 2, axis=3).sum(axis=(1, 2)) / n ** 2
    out = t1 - t2 + t3
    return out[0] if single else out


CRITERIA = {"CD": cd2_batch, "MD": md2_batch}


def discrepancy(X, crit="CD"):
    """返回偏差本身（开平方）。"""
    return float(np.sqrt(max(CRITERIA[crit](X), 0.0)))

# ---------------------------------------------------------------------------
# 2. 门限接受法构造（扩充）均匀设计
# ---------------------------------------------------------------------------

def _balanced_new_levels(existing_levels, n_new, q, rng):
    """给新点分配某一列的水平：优先使用已有点占用最少的水平，
    使“旧点 + 新点”在该列上尽可能接近 U 型（各水平等频）。"""
    counts = np.bincount(existing_levels, minlength=q).astype(float) if len(existing_levels) else np.zeros(q)
    chosen = []
    for _ in range(n_new):
        m = counts.min()
        cand = np.flatnonzero(counts == m)
        k = rng.choice(cand)
        chosen.append(k)
        counts[k] += 1
    chosen = np.array(chosen)
    rng.shuffle(chosen)
    return chosen


# 偏差的“核”表示：D^2 = c0^s - 2/n * sum_i prod_j a(x_ij) + 1/n^2 * sum_{i,k} prod_j c(x_ij, x_kj)
def _cd_a(x):
    z = np.abs(x - 0.5); return 1 + 0.5 * z - 0.5 * z ** 2

def _cd_c(x, y):
    return 1 + 0.5 * np.abs(x - 0.5) + 0.5 * np.abs(y - 0.5) - 0.5 * np.abs(x - y)

def _md_a(x):
    z = np.abs(x - 0.5); return 5.0 / 3 - 0.25 * z - 0.25 * z ** 2

def _md_c(x, y):
    d = np.abs(x - y)
    return 15.0 / 8 - 0.25 * np.abs(x - 0.5) - 0.25 * np.abs(y - 0.5) - 0.75 * d + 0.5 * d ** 2

KERNELS = {"CD": (13.0 / 12, _cd_a, _cd_c), "MD": (19.0 / 12, _md_a, _md_c)}


class _IncDisc:
    """支持“交换同一列两个元素”的增量偏差计算，每个候选只需 O(n s)。"""

    def __init__(self, X, crit):
        self.c0, self.fa, self.fc = KERNELS[crit]
        self.set(X)

    def set(self, X):
        self.X = X.copy()
        n, s = X.shape
        self.n, self.s = n, s
        self.g = np.prod(self.fa(X), axis=1)                                   # (n,)
        self.K = np.prod(self.fc(X[:, None, :], X[None, :, :]), axis=2)        # (n,n)
        self.S2, self.S3 = self.g.sum(), self.K.sum()

    def value(self, S2=None, S3=None):
        S2 = self.S2 if S2 is None else S2
        S3 = self.S3 if S3 is None else S3
        return self.c0 ** self.s - 2.0 / self.n * S2 + S3 / self.n ** 2

    def swap_values(self, a, b, col):
        """批量评估：在列 col 上交换行 a[i] 与 b[i]（数组），返回新偏差平方。"""
        X, K, g = self.X, self.K, self.g
        B = len(a)
        Xa = X[a].copy(); Xb = X[b].copy()                  # (B,s)
        Xa[:, col], Xb[:, col] = X[b, col], X[a, col]
        idx = np.arange(B)
        # 新 g
        ga, gb = np.prod(self.fa(Xa), 1), np.prod(self.fa(Xb), 1)
        S2 = self.S2 - g[a] - g[b] + ga + gb
        # 新 K 的第 a、b 行（对所有 k，先用旧 X，再修正 k=a,b）
        Ka = np.prod(self.fc(Xa[:, None, :], X[None, :, :]), axis=2)   # (B,n)
        Kb = np.prod(self.fc(Xb[:, None, :], X[None, :, :]), axis=2)
        Ka[idx, a] = np.prod(self.fc(Xa, Xa), 1); Ka[idx, b] = np.prod(self.fc(Xa, Xb), 1)
        Kb[idx, b] = np.prod(self.fc(Xb, Xb), 1); Kb[idx, a] = Ka[idx, b]
        old = 2 * (K[a].sum(1) + K[b].sum(1)) - (K[a, a] + K[b, b] + 2 * K[a, b])
        new = 2 * (Ka.sum(1) + Kb.sum(1)) - (Ka[idx, a] + Kb[idx, b] + 2 * Ka[idx, b])
        S3 = self.S3 - old + new
        return self.value(S2, S3)


def aug_ud(X_exist, n_new, s, q=None, crit="CD", rng=None,
           m_outer=20, m_inner=50, gamma=0.005, eta=0.1, alpha=0.8,
           return_trace=False):
    """扩充均匀设计 AugUD（门限接受法）。

    X_exist : (n1, s) 已有点（单位立方体坐标），可以为空数组；
    n_new   : 需要追加的点数 n2；
    q       : 新点所在网格的水平数，默认 q = n1 + n2；
    返回新点 (n2, s)。若 X_exist 为空，即为普通均匀设计 U_n(q^s)。
    邻域操作：在某一列上交换两个“新点”的水平（旧点固定不动）。
    """
    rng = np.random.default_rng(rng)
    X_exist = np.asarray(X_exist, dtype=float).reshape(-1, s)
    n1 = X_exist.shape[0]
    if q is None:
        q = n1 + n_new
    levels = (2 * np.arange(1, q + 1) - 1) / (2.0 * q)
    ex_lv = np.clip(np.floor(X_exist * q).astype(int), 0, q - 1) if n1 else np.zeros((0, s), int)
    L = np.column_stack([_balanced_new_levels(ex_lv[:, j], n_new, q, rng) for j in range(s)])
    D = _IncDisc(np.vstack([X_exist, levels[L]]), crit)
    cur = D.value()
    best_X, best_val = D.X.copy(), cur
    trace = [np.sqrt(cur)]
    if n_new >= 2:
        ME = int(max(1, min(50, n_new * (n_new - 1) // 2)))
        Th = gamma * cur
        for _ in range(m_outer):
            hits = 0
            for it in range(m_inner):
                col = it % s
                a = n1 + rng.integers(0, n_new, ME)
                b = n1 + rng.integers(0, n_new, ME)
                ok = D.X[a, col] != D.X[b, col]
                a, b = a[ok], b[ok]
                if len(a) == 0:
                    trace.append(np.sqrt(best_val)); continue
                vals = D.swap_values(a, b, col)
                k = int(np.argmin(vals))
                delta = vals[k] - cur
                p = 1.0 - min(1.0, max(0.0, delta / Th)) if Th > 0 else float(delta < 0)
                if rng.random() < p:
                    Xn = D.X.copy()
                    Xn[a[k], col], Xn[b[k], col] = D.X[b[k], col], D.X[a[k], col]
                    D.set(Xn); cur = D.value()
                    hits += 1
                    if cur < best_val:
                        best_val, best_X = cur, Xn.copy()
                trace.append(np.sqrt(best_val))
            Th = Th / alpha if hits / m_inner < eta else alpha * Th
    Xn = best_X[n1:]
    return (Xn, trace) if return_trace else Xn


def uniform_design(n, s, crit="CD", rng=None, **kw):
    """U_n(n^s) 均匀设计（门限接受法从随机 U 型设计出发优化）。"""
    return aug_ud(np.zeros((0, s)), n, s, q=n, crit=crit, rng=rng, **kw)

# ---------------------------------------------------------------------------
# 3. SeqUD 序贯均匀设计
# ---------------------------------------------------------------------------

class History:
    def __init__(self):
        self.X, self.y, self.stage, self.boxes = [], [], [], []

    def add(self, x, y, stage):
        self.X.append(np.array(x)); self.y.append(float(y)); self.stage.append(stage)

    def best_so_far(self):
        return np.maximum.accumulate(np.array(self.y))

    def best(self):
        i = int(np.argmax(self.y)); return self.X[i], self.y[i]


def sequd(f, s, budget, n_per_stage, crit="CD", augment="ud", rng=None,
          ta_kw=None):
    """序贯均匀设计。augment='ud' 为 AugUD 行扩充；'random' 为随机扩充（SeqRand）。"""
    rng = np.random.default_rng(rng)
    ta_kw = ta_kw or {}
    H = History()
    # 阶段 1：初始均匀设计
    n0 = min(n_per_stage, budget)
    if augment == "ud":
        X = uniform_design(n0, s, crit=crit, rng=rng, **ta_kw)
    else:
        X = rng.random((n0, s))
    H.boxes.append((np.zeros(s), np.ones(s)))
    for x in X:
        H.add(x, f(x), 1)
    stage = 1
    while len(H.y) < budget:
        stage += 1
        xb, _ = H.best()
        w = 0.5 ** (stage - 1)                         # 子空间边长逐轮减半
        lo = np.clip(xb - w / 2, 0.0, 1.0 - w)          # 越界时向内平移
        hi = lo + w
        H.boxes.append((lo, hi))
        Xall = np.array(H.X)
        inside = np.all((Xall >= lo - 1e-12) & (Xall <= hi + 1e-12), axis=1)
        X_loc = (Xall[inside] - lo) / w
        n_e = int(inside.sum())
        n_new = min(n_per_stage - n_e, budget - len(H.y))
        if n_new <= 0:          # 子空间内点已够：至少补 1/4 的点以保证继续搜索
            n_new = min(max(1, n_per_stage // 4), budget - len(H.y))
        if augment == "ud":
            Xn = aug_ud(X_loc, n_new, s, q=n_e + n_new, crit=crit, rng=rng, **ta_kw)
        else:
            Xn = rng.random((n_new, s))
        for x in lo + w * Xn:
            H.add(x, f(x), stage)
    return H

# ---------------------------------------------------------------------------
# 4. 对照方法
# ---------------------------------------------------------------------------

def random_search(f, s, budget, rng=None):
    rng = np.random.default_rng(rng)
    H = History()
    for x in rng.random((budget, s)):
        H.add(x, f(x), 1)
    return H


def grid_search(f, s, budget, rng=None):
    """每维 k 个等距水平（k^s <= budget），按随机顺序评价。"""
    rng = np.random.default_rng(rng)
    k = int(np.floor(budget ** (1.0 / s) + 1e-9))
    g = (np.arange(k) + 0.5) / k
    mesh = np.array(np.meshgrid(*[g] * s, indexing="ij")).reshape(s, -1).T
    rng.shuffle(mesh)
    H = History()
    for x in mesh:
        H.add(x, f(x), 1)
    return H


def oneshot_ud(f, s, budget, crit="CD", rng=None, ta_kw=None):
    """一次性把全部预算用于一个 U_T(T^s) 均匀设计（非序贯）。"""
    X = uniform_design(budget, s, crit=crit, rng=rng, **(ta_kw or {}))
    rng2 = np.random.default_rng(rng)
    order = rng2.permutation(budget)
    H = History()
    for x in X[order]:
        H.add(x, f(x), 1)
    return H


def gp_ei(f, s, budget, n_init=None, rng=None, n_cand=3000):
    """高斯过程 + 期望改进 (EI) 的贝叶斯优化。"""
    from scipy.stats import norm
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
    import warnings
    rng = np.random.default_rng(rng)
    n_init = n_init or max(5, 2 * s + 2)
    H = History()
    for x in rng.random((n_init, s)):
        H.add(x, f(x), 1)
    while len(H.y) < budget:
        X = np.array(H.X); y = np.array(H.y)
        kern = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=np.full(s, 0.3),
                                                          length_scale_bounds=(1e-2, 1e1), nu=2.5) \
            + WhiteKernel(1e-6, (1e-10, 1e-2))
        gp = GaussianProcessRegressor(kern, normalize_y=True, n_restarts_optimizer=2,
                                      random_state=int(rng.integers(1 << 31)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(X, y)
        xb = X[np.argmax(y)]
        cand = np.vstack([rng.random((n_cand, s)),
                          np.clip(xb + 0.05 * rng.standard_normal((n_cand // 3, s)), 0, 1)])
        mu, sd = gp.predict(cand, return_std=True)
        sd = np.maximum(sd, 1e-12)
        imp = mu - y.max()
        z = imp / sd
        ei = imp * norm.cdf(z) + sd * norm.pdf(z)
        x = cand[int(np.argmax(ei))]
        H.add(x, f(x), 2)
    return H


def tpe(f, s, budget, rng=None):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    seed = int(np.random.default_rng(rng).integers(1 << 31))
    H = History()

    def obj(trial):
        x = np.array([trial.suggest_float(f"x{j}", 0.0, 1.0) for j in range(s)])
        y = f(x)
        H.add(x, y, 1)
        return y
    st = optuna.create_study(direction="maximize",
                             sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(obj, n_trials=budget)
    return H
