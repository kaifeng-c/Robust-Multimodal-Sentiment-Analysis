"""Draw per-pattern curves from verified records, without any model downloads."""
from pathlib import Path
from statistics import mean

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from verify import MODES, read

ORDER = ("T", "AT", "VT", "AVT", "A", "V", "AV")
DATASETS = (("mosi", "#d62728", "o"), ("mosei", "#1f77b4", "^"))


def curves(records, metric):
    clean = next(r["metrics"]["plus"][metric] for r in records if r["kind"] == "clean")
    return {mode: [clean] + [
        mean(r["metrics"]["plus"][metric] for r in records
             if r["kind"] == mode and r["rate"] == i / 10)
        for i in range(1, 11)] for mode in MODES}


def plot_patterns():
    mpl.rcParams.update({"svg.hashsalt": "msa", "font.size": 14, "axes.edgecolor": "#aaaaaa",
                         "text.color": "#262626", "xtick.color": "#454545", "ytick.color": "#454545"})
    datasets = [read(tag + "_benchmark.json")["records"] for tag, _, _ in DATASETS]
    for filename, metric, title in [
        ("patterns", "acc", "Accuracy (%) ↑"), ("patterns_mae", "mae", "MAE ↓"),
        ("patterns_extra", "weighted_f1", "Weighted F1 ↑"), ("patterns_corr", "pearson", "Pearson r ↑"),
    ]:
        scores = [curves(records, metric) for records in datasets]
        scale = 100 if metric == "acc" else 1
        fig, axes = plt.subplots(2, 4, figsize=(14, 6.4))
        fig.subplots_adjust(left=.064, right=.982, top=.84, bottom=.125, wspace=.34, hspace=.43)
        for row, modes in zip(axes, (ORDER[:4], ORDER[4:])):
            values = [v * scale for c in scores for m in modes for v in c[m]]
            pad = (max(values) - min(values)) * .09
            for ax, mode in zip(row, modes):
                for (_, color, marker), data in zip(DATASETS, scores):
                    ax.plot(range(0,101,10), [v * scale for v in data[mode]], color=color,
                            marker=marker, ms=6, lw=2.4, clip_on=False)
                ax.set_title(mode, pad=7, fontsize=16, weight="bold")
                ax.set_xticks(range(0,101,20))
                ax.set_ylim(min(values)-pad, max(values)+pad)
                ax.yaxis.set_major_locator(MaxNLocator(5))
                ax.tick_params(length=0, pad=5, labelsize=13)
                ax.grid(color="#e8e8e8", lw=.85)
                ax.set_axisbelow(True)
        key = axes[1,3]
        key.axis("off")
        key.legend(axes[0,0].lines, ["CMU-MOSI", "CMU-MOSEI"], loc="upper left",
                   frameon=False, fontsize=16, borderpad=0, labelspacing=.6)
        key.text(.05,.45,"A   Audio\nV   Vision\nT   Text", transform=key.transAxes,
                 va="top", linespacing=1.5, color="#444444")
        fig.text(.064,.94,title, fontsize=19, weight="bold")
        fig.supxlabel("Target missing rate (%)", y=.024, fontsize=15)
        fig.savefig(Path("assets") / (filename + ".svg"), metadata={"Date": None})
        plt.close(fig)
        if metric == "acc":
            rows = [f"| {m} | {scores[0][m][5]:.2%} | {scores[1][m][5]:.2%} |" for m in ORDER]
    return rows
