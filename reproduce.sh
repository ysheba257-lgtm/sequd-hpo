#!/usr/bin/env sh
# 一键复现：重跑全部试验 → 画图、生成表格 → 打印论文中引用的关键数字。
# 在仓库根目录执行：sh reproduce.sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # 单线程 BLAS：更快，也更确定
PY=${PYTHON:-python}
mkdir -p figures
$PY code/run_experiments.py funcs 30      # 3 个测试函数，每种方法 30 次重复（约 3–5 分钟）
$PY code/run_experiments.py hpo 10        # 2 个超参数任务，每种方法 10 次重复（约 10–15 分钟）
$PY code/run_experiments.py heatmap       # SVM 的 40×40 网格，只用于画背景（约 3 分钟）
$PY code/fig_design.py                    # 第 2、3 节的示意图
$PY code/fig_results.py                   # 第 4 节的结果图与 results/table_*.tex
$PY code/fig_extra.py                     # 偏差对比、耗时、排名等补充图
$PY code/check_numbers.py                 # 打印论文正文中的关键数字
