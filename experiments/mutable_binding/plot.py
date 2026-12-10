"""Render the state dimension and rollout audit results."""

import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
BLUE = "#0072B2"
ORANGE = "#B54A00"


def read(name):
    return json.loads((HERE / name).read_text())


def main():
    linear = read("linear_action.json")
    audit = read("certification.json")
    amp = read("certification_amp.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.25), layout="constrained")
    plt.rcParams["pdf.fonttype"] = 42

    ax = axes[0]
    width = sorted({row["width"] for row in linear["runs"]})
    for name, color, marker, label in (
        ("relative_target_error", BLUE, "o", "Edited key"),
        ("relative_collateral_change", ORANGE, "s", "Other keys"),
    ):
        for mode, line in (("pair", "-"), ("hadamard", "--")):
            values = [mean(row[name] for row in linear["runs"]
                           if row["width"] == d and row["mode"] == mode) for d in width]
            ax.plot(width, values, color=color, marker=marker, markersize=4, linestyle=line,
                    label=f"{label}, {mode}")
    ax.axvline(linear["exact_dimension"], color="#59636D", linestyle=":", linewidth=1)
    ax.set(title="A   Best linear write", xlabel="State dimensions",
           ylabel="Relative error or change", ylim=(-0.03, 0.81))
    ax.legend(frameon=False, fontsize=6.9)

    ax = axes[1]
    horizons = (0, 8, 32, 128)
    for local, sweeps, color, marker, label in (
        (True, 4, ORANGE, "o", "Local write"),
        (False, 1, "#777777", "^", "Audit, one sweep"),
        (False, 4, BLUE, "s", "Audit, four sweeps"),
    ):
        data = [row for row in audit["runs"]
                if row["slots"] == 16 and row["mode"] == "pair"
                and row["local_write"] == local and row["sweeps"] == sweeps]
        values = [mean(hits / total for hits, total in
                       (row["metrics"][str(h)]["paired_query"] for row in data))
                  for h in horizons]
        ax.plot(horizons, values, color=color, marker=marker, markersize=4, label=label)
    amp_runs = [row for row in amp["runs"] if row["slots"] == 16 and row["mode"] == "pair"
                and row["sweeps"] == 4]
    values = [mean(hits / total for hits, total in
                   (row["metrics"][str(h)]["paired_query"] for row in amp_runs))
              for h in horizons]
    ax.plot(horizons, values, color="#24765B", marker="D", markersize=4, label="Audit, AMP")
    ax.set(title="B   Late paired query", xlabel="Key-local operations",
           ylabel="Pairs answered correctly", ylim=(-0.04, 1.08), xticks=(0, 32, 64, 96, 128))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, fontsize=6.9)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
        axis.tick_params(labelsize=8)
        axis.title.set_fontsize(10)
        axis.xaxis.label.set_size(8)
        axis.yaxis.label.set_size(8)
    fig.savefig(HERE / "static-vs-mutable.pdf")
    fig.savefig(HERE / "static-vs-mutable.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
