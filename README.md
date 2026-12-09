# 实验设计数值计算

本仓库是《基于序贯均匀设计的机器学习超参数优化》（实验设计课程结课论文）的全部数值计算代码与结果。

代码从零实现了中心化偏差 CD 与混合偏差 MD、门限接受法构造均匀设计、扩充均匀设计 AugUD 与序贯均匀设计 SeqUD，并在 3 个全局优化测试函数和 2 个机器学习超参数优化任务上，与随机扩充的 SeqRand、一次性均匀设计、随机搜索、网格搜索、高斯过程贝叶斯优化（GP-EI）和 TPE 进行比较。

## 方法与试验简介

超参数优化可以看作一类计算机试验：超参数是因素，取值范围是试验区域，交叉验证指标是响应。本仓库实现的序贯均匀设计（SeqUD，Yang & Zhang 2021）按轮进行。

（1）第 1 轮在整个区域 [0,1]<sup>s</sup> 上安排一个均匀设计 U<sub>n</sub>(n<sup>s</sup>)，用门限接受法最小化中心化偏差 CD（或混合偏差 MD）得到。

（2）以当前最优点为中心，把搜索区域的边长减半。落在新区域内的已有试验点保留，只用扩充均匀设计（AugUD，行扩充）补足新点，使新旧点合起来尽量均匀。

（3）重复第（2）步，直到用完评价预算。

偏差的计算利用核表示做了增量更新：交换某一列的两个元素后，新偏差只需 O(ns) 的计算量，见 `sequd.py` 中的 `_IncDisc`。

对照方法包括随机扩充的 SeqRand（与 SeqUD 的唯一区别是每轮新点随机生成，用于检验均匀扩充的作用）、一次性均匀设计、随机搜索、网格搜索、高斯过程贝叶斯优化 GP-EI 和 TPE（optuna）。试验分两部分。第一部分是 3 个测试函数：Branin 与对数 Goldstein–Price 为二维问题，总预算 T = 50，每轮 n = 15；Hartmann-6 为六维问题，T = 100，n = 25。每种方法重复 30 次，以遗憾值为指标。第二部分是 2 个超参数任务：RBF 核 SVM 在手写数字数据上（2 个超参数，T = 50），直方图梯度提升树在乳腺癌数据上（4 个超参数，T = 60）。以 5 折交叉验证指标为目标，每种方法重复 10 次，并报告最优配置的测试集准确率。

主要结论是：SeqUD 明显优于网格搜索、随机搜索和一次性均匀设计；在光滑的测试函数上 GP-EI 最好，但每次运行的算法开销是 SeqUD 的 4 到 12 倍；均匀扩充相比随机扩充显著改善了最坏情形。8 种方法在 5 个问题上的平均排名为 GP-EI 2.0、SeqUD (CD) 2.4、TPE 2.8。

## 目录结构

| 路径 | 内容 |
|---|---|
| `code/sequd.py` | CD/MD 计算、增量更新、门限接受法、AugUD、SeqUD 及各对照方法 |
| `code/problems.py` | 3 个测试函数（Branin、对数 Goldstein–Price、Hartmann-6）与 2 个超参数任务（SVM-digits、HGB-cancer） |
| `code/run_experiments.py` | 多进程运行全部重复试验，结果写入 `results/*.pkl` |
| `code/fig_design.py` | 第 2、3 节的示意图（均匀设计、扩充方式、门限接受法收敛、Branin 逐轮收缩） |
| `code/fig_results.py` | 第 4 节的结果图，以及论文表格 `results/table_funcs.tex`、`results/table_hpo.tex` |
| `code/fig_extra.py` | 偏差随点数变化、算法耗时、综合排名、HGB 投影、SVM 曲面、逐阶段遗憾值等补充图 |
| `code/check_numbers.py` | 从结果文件重新计算论文正文引用的关键数字（排名、倍数、p 值等），便于逐项核对 |
| `code/compare_results.py` | 逐条比较两份结果是否逐位相同 |
| `code/style.py` | 作图风格（中文字体、配色） |
| `results/` | 论文使用的原始结果：`func.pkl`、`hpo.pkl`（每次运行的全部试验点、响应值、用时）、`svm_heatmap.npy`、两张 LaTeX 表 |
| `figures/` | 由上述脚本生成的全部图（PNG 与 PDF） |

## 运行环境

需要 Python 3.12（3.10 及以上应均可运行）。依赖及版本见 `requirements.txt`，`requirements-lock.txt` 是包含间接依赖的完整锁定。作图需要中文字体：Linux 上为文泉驿正黑（`sudo apt install fonts-wqy-zenhei`），Windows 上自动使用微软雅黑或黑体，macOS 上使用苹方。

## 运行步骤

```bash
# 1. 建立虚拟环境并安装依赖
python -m venv .venv
source .venv/bin/activate          # Windows：.venv\Scripts\activate
pip install -r requirements.txt

# 2. 一键复现（Linux / macOS；共约 20 分钟，4 进程）
sh reproduce.sh
```

`reproduce.sh` 依次执行以下命令，Windows 上可以先运行 `set OMP_NUM_THREADS=1`，再逐条手动运行：

```bash
python code/run_experiments.py funcs 30   # 测试函数：每种方法 30 次重复，共 633 次运行
python code/run_experiments.py hpo 10     # 超参数任务：每种方法 10 次重复，共 142 次运行
python code/run_experiments.py heatmap    # SVM 在 40×40 网格上的交叉验证准确率（只用于画背景）
python code/fig_design.py
python code/fig_results.py
python code/fig_extra.py
python code/check_numbers.py              # 打印论文中的关键数字
```

注意 `run_experiments.py` 不带参数时默认重复 20 次，与论文设置（测试函数 30 次、超参数任务 10 次）不同，请按上面的参数运行。只想重画图、不想重跑试验时，直接使用仓库中的 `results/`，跳过前三条命令即可。

重跑后，可以用下面的命令检查自己的结果与仓库附带的结果是否逐位相同（需要在重跑之前把附带的结果另存一份）：

```bash
cp -r results results_paper              # 在重跑之前执行
sh reproduce.sh
python code/compare_results.py results_paper results
```

## 随机种子

所有随机性都由固定种子控制，不依赖运行顺序或进程数。第 r 次重复（r = 0, 1, …）的种子为 1000 + r，传给 `numpy.random.default_rng`，GP-EI 的优化器重启种子与 TPE 的采样种子也由它派生。网格搜索是确定性方法，只运行一次。两个超参数任务的训练/测试划分与 5 折交叉验证划分均固定 `random_state=0`，梯度提升树也固定 `random_state=0`，因此同一组超参数的目标函数值是确定的。示意图中的设计使用脚本内写明的固定种子，例如 `uniform_design(..., rng=1)`。

## 复现性说明

我们在一个全新的 Python 3.12 虚拟环境中（`requirements.txt` 中的版本，Linux x86-64，4 核）按上面的步骤从头重跑了全部试验，并用 `compare_results.py` 与论文使用的结果逐条比较，结果如下表。

| 内容 | 结果 |
|---|---|
| 测试函数 633 次运行的全部试验点与响应值 | 逐位相同 |
| 超参数任务 142 次运行的全部试验点、交叉验证值、最优配置与测试集准确率 | 逐位相同 |
| SVM 40×40 热力图 | 逐位相同 |
| `results/table_funcs.tex` | 完全相同 |
| `results/table_hpo.tex` | 除“用时”两列外完全相同 |
| `check_numbers.py` 打印的论文关键数字（综合排名 GP-EI 2.0 / SeqUD (CD) 2.4 / TPE 2.8、遗憾值之比、90% 分位数倍数、各 p 值、SVM 达标次数等） | 除耗时外全部一致 |
| 第 2、3 节的均匀设计构造（CD ≈ 0.0278 与 0.100，扩充示意的 1.6 倍与 4 倍） | 一致，且与 `results/` 无关 |

在 `requirements.txt` 的版本下，所有试验点、响应值、表格中的数值、排名、p 值和图形内容都可以逐位复现。以下几类结果只能近似复现。

（1）耗时。论文表 `table_hpo.tex` 的“用时”列、图 `fig_overhead`，以及正文中“GP-EI 单次运行 6.0 秒 / 19.0 秒，SeqUD 1.1 秒 / 1.7 秒”等数字，都取决于 CPU、核数和线程设置。重跑时的绝对数值会不同（在上述环境中约为原值的 0.6 倍），但 GP-EI 的开销约为 SeqUD 的 4 到 12 倍这一相对关系保持不变。仓库中 `results/` 保留的是论文使用的原始结果。

（2）换用其他依赖版本。我们用 scikit-learn 1.5.2、optuna 4.0.0、numpy 2.1 抽查了部分运行。SeqUD (CD/MD)、SeqRand、一次性均匀设计、随机搜索、网格搜索与 GP-EI 在测试函数上仍然逐位相同，SVM-digits 上抽查的 SeqUD、GP-EI 和随机搜索也逐位相同。TPE 的结果不同，因为 optuna 不同版本的 TPE 采样器实现不同。HGB-cancer 上所有方法的数值都有小幅变化（第 3 位有效数字），因为 scikit-learn 不同版本的直方图梯度提升树实现有差异。因此严格复现请使用 `requirements.txt` 中的版本；换用其他版本时，均值、排名和结论通常相近，但个别数字，尤其是 TPE 与 HGB-cancer 的结果，可能有微小差别。

（3）numpy 随机数流。numpy 不保证 `default_rng` 的各类抽样方法在大版本之间完全不变，跨大版本时也可能出现上述差别。

（4）线程数。GP-EI 的拟合使用 BLAS。`reproduce.sh` 设置 `OMP_NUM_THREADS=1`，以保证确定性，并避免 4 个进程同时多线程造成严重变慢。在不同 CPU 指令集上，浮点运算的最后一位可能不同，理论上可能改变 GP-EI 的个别选点，上述重跑中没有出现这种情况。

## 参考文献

[1] Yang Z., Zhang A. (2021). Hyperparameter optimization via sequential uniform designs. *Journal of Machine Learning Research*, 22(149), 1–47.

[2] 方开泰, 刘民千, 周永道. 试验设计与建模（第 2 版）. 北京: 高等教育出版社, 2024.

[3] Fang K.-T., Liu M.-Q., Qin H., Zhou Y.-D. (2018). *Theory and Application of Uniform Experimental Designs*. Springer.
