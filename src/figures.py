"""实验趋势图、散点图和回归残差图，输出可直接用于报告的PNG。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analysis import fert_controls, residuals
from .data import FERT, INDICATORS, YEAR, YIELD

EARLY, LATE = "#0b716d", "#b25224"
COLORS = ("#126c64", "#a65220", "#9a4c63", "#306cab")


def setup():
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "axes.axisbelow": True, "axes.labelcolor": "#344d50",
                         "xtick.color": "#496064", "ytick.color": "#496064"})


def save(fig, path):
    try:
        fig.savefig(path, dpi=155, facecolor="white", bbox_inches="tight", pad_inches=.22)
    finally:
        plt.close(fig)


def trends(data, folder):
    year = data[:, YEAR]
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(9.3, 8.4), layout="constrained")
    fig.suptitle("徐州市小麦单产、区域施肥强度与生长季气候", fontsize=18)
    for ax, (col, label, unit), color in zip(axes, INDICATORS, COLORS):
        ax.plot(year, data[:, col], color=color, marker="o", markersize=4)
        ax.axvline(2008, ls="--", lw=1, color="#76888b")
        ax.grid(axis="y", alpha=.23)
        ax.set_title(f"{label}（{unit}）", loc="left", color=color, fontsize=12)
        ax.margins(y=.25)
    axes[1].annotate("2008年峰值", (2008, data[year == 2008, FERT][0]),
                     xytext=(9, 3), textcoords="offset points", color=COLORS[1], fontsize=10)
    axes[-1].set_xticks([1998, 2000, 2004, 2008, 2012, 2016, 2020, 2024])
    axes[-1].set_xlabel("小麦收获年")
    save(fig, folder / "02_收获年趋势.png")


def scatter(ax, years, x, y):
    early = years <= 2008
    for mask, color, label in ((early, EARLY, "1998—2008"), (~early, LATE, "2009—2024")):
        ax.scatter(x[mask], y[mask], s=40, color=color, label=label,
                   edgecolor="white", linewidth=.6, zorder=3)
    for year, offset in ((1999, (4, 6)), (2008, (5, -13))):
        idx = np.flatnonzero(years == year)[0]
        ax.annotate(str(year), (x[idx], y[idx]), xytext=offset, textcoords="offset points", fontsize=9)
    ax.margins(.12)
    ax.grid(alpha=.2)


def scatters(data, folder):
    for col, label, unit in INDICATORS[1:]:
        fig, ax = plt.subplots(figsize=(6.5, 4.2), layout="constrained")
        x, y = data[:, col], data[:, YIELD]
        scatter(ax, data[:, YEAR], x, y)
        ax.set(title=f"徐州小麦单产与{label}", xlabel=f"{label}（{unit}）", ylabel="小麦单产（公斤/亩）")
        ax.legend(title=f"全期原始相关 r = {np.corrcoef(x, y)[0, 1]:+.2f}", frameon=False)
        save(fig, folder / f"单产与{label}_散点图.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for ax, trend in zip(axes, (False, True)):
        x, y = residuals(data[:, [FERT, YIELD]], fert_controls(data, with_year=trend)).T
        scatter(ax, data[:, YEAR], x, y)
        limits = np.array(ax.get_xlim())
        ax.plot(limits, np.polyval(np.polyfit(x, y, 1), limits), color="#444", lw=1.2)
        ax.set_xlim(limits)
        name = "控制气温、降水和线性年份趋势" if trend else "控制气温、降水"
        ax.set(title=f"{name}\n偏相关 r = {np.corrcoef(x, y)[0,1]:+.2f}",
               xlabel="施肥强度残差（折纯公斤/亩）", ylabel="单产残差（公斤/亩）")
    axes[0].legend(frameon=False, fontsize=9)
    save(fig, folder / "单产与区域施肥强度_偏相关残差.png")


def regression_diagnostics(data, fitted, error, folder):
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.8), layout="constrained")
    axes[0].plot(data[:, YEAR], error, marker="o", ms=4, color=EARLY)
    axes[0].set(title="按收获年检查残差", xlabel="收获年", ylabel="单产残差（公斤/亩）")
    axes[1].scatter(fitted, error, color=LATE, s=28)
    axes[1].set(title="拟合水平与残差", xlabel="拟合单产（公斤/亩）", ylabel="单产残差（公斤/亩）")
    for ax in axes:
        ax.axhline(0, lw=1, color="#888", ls="--")
        ax.grid(axis="y", alpha=.2)
    save(fig, folder / "全期回归_残差诊断.png")
