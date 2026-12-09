"""统一的作图风格：中文字体、配色、线宽。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for p in ["/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]:          # Linux 上的文泉驿正黑
    try:
        font_manager.fontManager.addfont(p)
    except Exception:
        pass

# 中文字体按顺序回退：Linux 文泉驿 → Windows 微软雅黑/黑体 → macOS 苹方 → Noto；只保留本机已安装的
_installed = {f.name for f in font_manager.fontManager.ttflist}
_CJK = [f for f in ["WenQuanYi Zen Hei", "Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC"]
        if f in _installed]

plt.rcParams.update({
    "font.family": _CJK + ["DejaVu Sans"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "dejavusans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.edgecolor": "#888888",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "xtick.color": "#555555",
    "ytick.color": "#555555",
    "legend.frameon": False,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
    "figure.dpi": 110,
})

# 固定顺序的分类色（每种方法颜色固定，不随排名变化）
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METHOD_STYLE = {
    "SeqUD-CD":   dict(color="#257de0", ls="-",  lw=2.2, label="SeqUD (CD)"),
    "SeqUD-MD":   dict(color="#6a4ce2", ls="-",  lw=1.6, label="SeqUD (MD)"),
    "SeqRand":    dict(color="#00b894", ls="--", lw=1.6, label="SeqRand（随机扩充）"),
    "UD-oneshot": dict(color="#f2a600", ls="-.", lw=1.6, label="一次性均匀设计"),
    "Random":     dict(color="#888888", ls=":",  lw=1.8, label="随机搜索"),
    "Grid":       dict(color="#555555", ls="-",  lw=1.2, label="网格搜索"),
    "GP-EI":      dict(color="#ec4647", ls="-",  lw=1.8, label="贝叶斯优化 (GP-EI)"),
    "TPE":        dict(color="#f47230", ls="--", lw=1.6, label="TPE"),
}
OLD_C, NEW_C = "#ec4647", "#257de0"     # 扩充示意：旧点红、新点蓝
STAGE_C = PAL                         # 各阶段颜色
