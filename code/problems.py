"""试验问题：三个全局优化测试函数 + 两个机器学习超参数优化任务。
所有目标函数都定义在单位立方体 [0,1]^s 上，并取“越大越好”。"""
import numpy as np

# ---------------------------------------------------------------------------
# 全局优化测试函数（取负号转化为最大化）
# ---------------------------------------------------------------------------

def branin(u):
    x1 = -5 + 15 * u[0]; x2 = 15 * u[1]
    a, b, c, r, s, t = 1, 5.1 / (4 * np.pi ** 2), 5 / np.pi, 6, 10, 1 / (8 * np.pi)
    return -(a * (x2 - b * x1 ** 2 + c * x1 - r) ** 2 + s * (1 - t) * np.cos(x1) + s)


def goldstein_price_log(u):
    x1 = -2 + 4 * u[0]; x2 = -2 + 4 * u[1]
    f1 = 1 + (x1 + x2 + 1) ** 2 * (19 - 14 * x1 + 3 * x1 ** 2 - 14 * x2 + 6 * x1 * x2 + 3 * x2 ** 2)
    f2 = 30 + (2 * x1 - 3 * x2) ** 2 * (18 - 32 * x1 + 12 * x1 ** 2 + 48 * x2 - 36 * x1 * x2 + 27 * x2 ** 2)
    return -np.log(f1 * f2)


_HA = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14],
                [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]])
_HP = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                       [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]])
_HALPHA = np.array([1.0, 1.2, 3.0, 3.2])


def hartmann6(u):
    u = np.asarray(u)
    return float(np.sum(_HALPHA * np.exp(-np.sum(_HA * (u - _HP) ** 2, axis=1))))


TEST_FUNCS = {
    # 名称: (函数, 维数, 最大值, 总预算 T, 每阶段点数 n)
    "Branin": (branin, 2, -0.397887, 50, 15),
    "Goldstein-Price (log)": (goldstein_price_log, 2, -np.log(3.0), 50, 15),
    "Hartmann-6": (hartmann6, 6, 3.32237, 100, 25),
}

# ---------------------------------------------------------------------------
# 超参数优化任务
# ---------------------------------------------------------------------------

class SVMDigits:
    """RBF-SVM 在手写数字数据集 digits 上的 5 折交叉验证准确率。
    超参数：log2(C) ∈ [-5, 15]，log2(gamma) ∈ [-15, 3]（LIBSVM 推荐的网格范围）。"""
    name = "SVM-digits"
    s = 2
    lo = np.array([-5.0, -15.0]); hi = np.array([15.0, 3.0])
    labels = [r"$\log_2 C$", r"$\log_2 \gamma$"]

    def __init__(self):
        from sklearn.datasets import load_digits
        from sklearn.model_selection import train_test_split, StratifiedKFold
        X, y = load_digits(return_X_y=True)
        self.Xtr, self.Xte, self.ytr, self.yte = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=0)
        self.cv = StratifiedKFold(5, shuffle=True, random_state=0)

    def params(self, u):
        z = self.lo + (self.hi - self.lo) * np.asarray(u)
        return dict(C=2.0 ** z[0], gamma=2.0 ** z[1])

    def model(self, u):
        from sklearn.svm import SVC
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), SVC(**self.params(u)))

    def __call__(self, u):
        from sklearn.model_selection import cross_val_score
        return float(cross_val_score(self.model(u), self.Xtr, self.ytr, cv=self.cv).mean())

    def test_score(self, u):
        m = self.model(u).fit(self.Xtr, self.ytr)
        return float(m.score(self.Xte, self.yte))


class HGBCancer:
    """直方图梯度提升树在乳腺癌数据集上的 5 折交叉验证负对数损失（越大越好）。
    超参数：log10(学习率) ∈ [-3, 0]，log2(最大叶子数) ∈ [1, 6]，
    最小叶子样本数 ∈ [1, 60]，log10(L2 正则) ∈ [-4, 1]。"""
    name = "HGB-cancer"
    s = 4
    lo = np.array([-3.0, 1.0, 1.0, -4.0]); hi = np.array([0.0, 6.0, 60.0, 1.0])
    labels = [r"$\log_{10}\eta$", r"$\log_2 L$", "min_leaf", r"$\log_{10}\lambda$"]

    def __init__(self):
        from sklearn.datasets import load_breast_cancer
        from sklearn.model_selection import train_test_split, StratifiedKFold
        X, y = load_breast_cancer(return_X_y=True)
        self.Xtr, self.Xte, self.ytr, self.yte = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=0)
        self.cv = StratifiedKFold(5, shuffle=True, random_state=0)

    def params(self, u):
        z = self.lo + (self.hi - self.lo) * np.asarray(u)
        return dict(learning_rate=10 ** z[0], max_leaf_nodes=int(round(2 ** z[1])) if 2 ** z[1] >= 2 else 2,
                    min_samples_leaf=int(round(z[2])), l2_regularization=10 ** z[3])

    def model(self, u):
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=100, early_stopping=False,
                                              random_state=0, **self.params(u))

    def __call__(self, u):
        from sklearn.model_selection import cross_val_score
        return float(cross_val_score(self.model(u), self.Xtr, self.ytr, cv=self.cv,
                                     scoring="neg_log_loss").mean())

    def test_score(self, u):
        m = self.model(u).fit(self.Xtr, self.ytr)
        return float(m.score(self.Xte, self.yte))


HPO_TASKS = {"SVM-digits": (SVMDigits, 50, 15), "HGB-cancer": (HGBCancer, 60, 20)}
