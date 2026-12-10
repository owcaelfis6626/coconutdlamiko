"""Render the supervised Pythia-31M figure from its archived counts."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, PercentFormatter


HERE = Path(__file__).resolve().parent
MODES = {
    "additive": {"color": "#0072B2", "marker": "o"},
    "hadamard": {"color": "#B54A00", "marker": "s"},
}
INK = "#20252B"
SUBTLE = "#5D6770"


def percent(counts):
    hits, total = counts
    return 100 * hits / total


def case_percent(metrics, case):
    groups = [counts for key, counts in metrics.items() if key.endswith("/" + case)]
    return percent(tuple(map(sum, zip(*groups))))


def panel(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", fontweight="bold", pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)


def chance(ax, vertical=False):
    draw = ax.axvline if vertical else ax.axhline
    draw(50, color=SUBTLE, linestyle=(0, (3, 3)), linewidth=0.8, zorder=1)


def paired_points(ax, categories, series, limit, *, baseline=False, annotate=False):
    ax.set_yticks(range(len(categories)), categories)
    ax.set_ylim(len(categories) - 0.55, -0.55)
    ax.set_xlim(*limit)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.grid(axis="x", color="#E5E9EC", linewidth=0.65)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    if baseline:
        chance(ax, vertical=True)
    for (mode, style), offset in zip(MODES.items(), (-0.12, 0.12)):
        y = [i + offset for i in range(len(categories))]
        values = series[mode]
        ax.plot(values, y, linestyle="none", markersize=4.5, **style)
        if annotate:
            for x, row in zip(values, y):
                ax.annotate(f"{x:.1f}", (x, row), xytext=(5, 0),
                            textcoords="offset points", va="center",
                            fontsize=6.8, color=style["color"])


def main():
    report = json.loads((HERE.parent / "pythia-31m-supervised.json").read_text())
    last = {mode: report[mode][-1] for mode in MODES}
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#88939D",
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 3,
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, grid = plt.subplots(2, 2, figsize=(7.2, 5.1))
    fig.subplots_adjust(left=0.18, right=0.975, bottom=0.105, top=0.79,
                        wspace=0.76, hspace=0.67)
    fig.text(0.055, 0.955, "Supervised two-hop graph reasoning in Pythia-31M",
             fontsize=13.2, fontweight="bold", va="top")
    handles = [
        Line2D([], [], linestyle="none", markersize=4.8, label=mode.capitalize(), **style)
        for mode, style in MODES.items()
    ]
    handles.append(Line2D([], [], color=SUBTLE, linestyle=(0, (3, 3)), linewidth=0.8,
                          label="Binary-choice chance"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.892),
               frameon=False, ncol=3, borderaxespad=0, handlelength=2.1)

    ax = grid[0, 0]
    panel(ax, "A", "Accuracy during fine-tuning")
    chance(ax)
    epochs = range(1, report["epochs"] + 1)
    for mode, style in MODES.items():
        ax.plot(list(epochs), [percent(row["all"]) for row in report[mode]],
                linewidth=1.35, markersize=4.5, **style)
    ax.set_xticks(list(epochs))
    ax.set(xlabel="Epoch", ylabel="Accuracy", ylim=(48, 62), xlim=(0.82, 4.18))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.grid(axis="y", color="#E5E9EC", linewidth=0.65)

    ax = grid[0, 1]
    panel(ax, "B", "Choice by branch count")
    keys = ("b1", "b2", "b4", "all", "shuffled")
    paired_points(ax, ("B = 1", "B = 2", "B = 4", "All", "Shuffled state"),
                  {mode: [percent(row[k]) for k in keys] for mode, row in last.items()},
                  (40, 85), baseline=True)
    ax.set_xticks((40, 50, 60, 70, 80))
    ax.set_xlabel("Accuracy")

    ax = grid[1, 0]
    panel(ax, "C", "Choice by distractor type")
    keys = ("node_ctrl", "chg_ctrl", "trap_fin", "trap_mid")
    paired_points(ax, ("Unreachable city", "Unused cost", "Swapped final cost", "Mixed-hop cost"),
                  {mode: [case_percent(row, k) for k in keys] for mode, row in last.items()},
                  (40, 85), baseline=True)
    ax.set_xticks((40, 50, 60, 70, 80))
    ax.set_xlabel("Accuracy")

    ax = grid[1, 1]
    panel(ax, "D", "State recovery and swaps")
    paired_points(ax, ("Hop 1 city–cost", "Hop 2 city–cost", "Both swap variants"),
                  {mode: [percent(counts) for counts in
                          (*row["reachable_pairs"], row["counterfactual_pair"])]
                   for mode, row in last.items()},
                  (0, 60), annotate=True)
    ax.set_xlabel("Correct (%)")

    basename = HERE / "pythia-31m-supervised"
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(basename.with_suffix("." + suffix), dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
