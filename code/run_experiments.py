"""运行全部对比实验，结果保存到 ../results/*.pkl。
用法：python run_experiments.py [funcs|hpo|heatmap|all] [重复次数]"""
import sys, os, time, pickle
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

import sequd as S
import problems as P

METHODS = ["SeqUD-CD", "SeqUD-MD", "SeqRand", "UD-oneshot", "Random", "Grid", "GP-EI", "TPE"]


def run_method(method, f, s, T, n, seed):
    if method == "SeqUD-CD":
        return S.sequd(f, s, T, n, crit="CD", augment="ud", rng=seed)
    if method == "SeqUD-MD":
        return S.sequd(f, s, T, n, crit="MD", augment="ud", rng=seed)
    if method == "SeqRand":
        return S.sequd(f, s, T, n, augment="random", rng=seed)
    if method == "UD-oneshot":
        return S.oneshot_ud(f, s, T, rng=seed)
    if method == "Random":
        return S.random_search(f, s, T, rng=seed)
    if method == "Grid":
        return S.grid_search(f, s, T, rng=seed)
    if method == "GP-EI":
        return S.gp_ei(f, s, T, rng=seed)
    if method == "TPE":
        return S.tpe(f, s, T, rng=seed)
    raise ValueError(method)


_TASK_CACHE = {}


def job(args):
    kind, pname, method, seed = args
    t0 = time.time()
    if kind == "func":
        f, s, fmax, T, n = P.TEST_FUNCS[pname]
        obj = f
    else:
        cls, T, n = P.HPO_TASKS[pname]
        if pname not in _TASK_CACHE:
            _TASK_CACHE[pname] = cls()
        obj = _TASK_CACHE[pname]; s = obj.s
    H = run_method(method, obj, s, T, n, seed)
    rec = dict(problem=pname, method=method, seed=seed, X=np.array(H.X), y=np.array(H.y),
               stage=np.array(H.stage), boxes=H.boxes, time=time.time() - t0)
    if kind == "hpo":
        xb, _ = H.best()
        rec["test"] = obj.test_score(xb)
        rec["best_params"] = obj.params(xb)
    return rec


def run(kind, reps, procs=4):
    names = list(P.TEST_FUNCS) if kind == "func" else list(P.HPO_TASKS)
    jobs = [(kind, p, m, 1000 + r) for p in names for m in METHODS for r in range(reps)
            if not (m == "Grid" and r > 0)]                 # 网格搜索是确定性的，只做一次
    jobs.sort(key=lambda j: j[3])
    t0 = time.time()
    with Pool(procs) as pool:
        res = []
        for i, rec in enumerate(pool.imap_unordered(job, jobs)):
            res.append(rec)
            if (i + 1) % 20 == 0:
                print(f"[{kind}] {i+1}/{len(jobs)}  {time.time()-t0:.0f}s", flush=True)
    with open(os.path.join(OUT, f"{kind}.pkl"), "wb") as fh:
        pickle.dump(res, fh)
    print(f"[{kind}] done in {time.time()-t0:.0f}s", flush=True)


def _heat(args):
    i, j, k = args
    if "svm" not in _TASK_CACHE:
        _TASK_CACHE["svm"] = P.SVMDigits()
    return i, j, _TASK_CACHE["svm"](np.array([(i + 0.5) / k, (j + 0.5) / k]))


def heatmap(k=40, procs=4):
    """在 k×k 网格上计算 SVM 的交叉验证准确率，只用于画背景热力图。"""
    t0 = time.time()
    Z = np.zeros((k, k))
    with Pool(procs) as pool:
        for i, j, v in pool.imap_unordered(_heat, [(i, j, k) for i in range(k) for j in range(k)], chunksize=8):
            Z[i, j] = v
    np.save(os.path.join(OUT, "svm_heatmap.npy"), Z)
    print(f"[heatmap] done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    if what in ("funcs", "all"):
        run("func", reps)
    if what in ("hpo", "all"):
        run("hpo", reps)
    if what in ("heatmap", "all"):
        heatmap()
