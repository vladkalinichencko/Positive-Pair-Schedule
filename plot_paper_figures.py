#!/usr/bin/env python3
"""Figure 2 and Figure 6 of the paper from the run logs.

Each run directory written by main.py holds a metrics.jsonl with one record per
logged step and one record per evaluation. This script averages the records of
each epoch and draws:

* Figure 2 (CIFAR-10): temperature, kNN accuracy, effective rank;
* Figure 6 (CIFAR100-LT): kNN accuracy, linear-probe accuracy, temperature.

Run after the sweeps, from the repository root:

    python3 plot_paper_figures.py --results results --figures figures

The run names follow build_run_name of main.py, so a sweep with the default
epoch counts needs no arguments beyond the paths.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE = "#FCFCFD"
PANEL = "#FFFFFF"
INK = "#1F2430"
GRID = "#E6E8F0"
AXIS = "#D7DBE7"

STYLE = {
    "Static tau=0.2": ("#E69F00", "s", 0),
    "Static tau=0.5": ("#009E73", "D", 1),
    "Kukleva et al.": ("#56B4E9", "^", 10),
    "Huang et al.": ("#7E57C2", "<", 11),
    "Manna et al.": ("#C51B7D", ">", 12),
    "Qiu et al.": ("#6F768A", "h", 13),
    "PPS": ("#0067B1", "o", 20),
}

LOOK = {"axis": 8.5, "tick": 7.5, "legend": 8, "line": 1.5, "pps_line": 2.2, "marker": 3.6, "edge": 0.5}

CIFAR10_RUNS = {
    "Static tau=0.2": "cifar10_static_tau0.2_e{epochs}_s0",
    "Static tau=0.5": "cifar10_static_tau0.5_e{epochs}_s0",
    "Kukleva et al.": "cifar10_cosine_tau0.1-0.5_period200_e{epochs}_s0",
    "Huang et al.": "cifar10_macl_tau0.1_alpha0.5_e{epochs}_s0",
    "Manna et al.": "cifar10_dystress_tau0.07-0.2_e{epochs}_s0",
    "Qiu et al.": "cifar10_qiu_tau0.1_range0.05-0.7_rho0.3_e{epochs}_s0",
    "PPS": "cifar10_pps_alpha1_e{epochs}_s0",
}

LONG_TAIL_RUNS = {
    "Static tau=0.2": "cifar100_lt_static_tau0.2_e{epochs}_s0",
    "Kukleva et al.": "cifar100_lt_cosine_tau0.1-1_period400_e{epochs}_s0",
    "PPS": "cifar100_lt_pps_alpha1_e{epochs}_s0",
}

FIGURE_2_PANELS = (
    ("temperature", "Temperature $\\tau$", "schedule"),
    ("knn", "kNN accuracy (%)", "all classes"),
    ("effective_rank", "Effective rank", "embeddings"),
)

FIGURE_6_PANELS = (
    ("knn", "kNN accuracy (%)", "all classes"),
    ("probe", "Linear probe accuracy (%)", "all classes"),
    ("temperature", "Temperature $\\tau$", "schedule"),
)

METRIC_KEYS = {
    "temperature": "schedule/applied_temperature",
    "knn": "quality/knn_accuracy",
    "probe": "quality/linear_probe_accuracy",
    "effective_rank": "quality/effective_rank",
}


def load_curves(run_directory: Path):
    """Mean of every logged metric per epoch, as one array per metric."""
    metrics_path = run_directory / "metrics.jsonl"

    if not metrics_path.exists():
        raise FileNotFoundError(f"no metrics.jsonl in {run_directory}")

    epoch_values = defaultdict(lambda: defaultdict(list))

    with metrics_path.open(encoding="utf-8") as metrics_file:
        for line in metrics_file:
            record = json.loads(line)
            epoch = int(record.get("training/epoch", 0))

            for name, key in METRIC_KEYS.items():
                if key in record:
                    epoch_values[name][epoch].append(record[key])

    epochs = np.array(sorted(epoch_values["temperature"]))
    curves = {"epoch": epochs}

    for name in METRIC_KEYS:
        per_epoch = epoch_values[name]
        curves[name] = np.array([
            float(np.mean(per_epoch[epoch])) if epoch in per_epoch else np.nan
            for epoch in epochs
        ])

    return curves


def draw_curve(axis, x, y, label):
    color, marker, _ = STYLE[label]
    is_pps = label == "PPS"
    finite = np.isfinite(y)
    axis.plot(
        x[finite],
        y[finite],
        color=color,
        linewidth=LOOK["pps_line"] if is_pps else LOOK["line"],
        marker=marker,
        markersize=LOOK["marker"],
        markeredgecolor="white",
        markeredgewidth=LOOK["edge"],
        markevery=max(1, int(finite.sum()) // 6),
        alpha=0.97 if is_pps else 0.85,
        label=label.replace("tau=", "$\\tau=$"),
        zorder=3 if is_pps else 2,
    )


def style_axis(axis, title, ylabel):
    axis.set_facecolor(PANEL)
    axis.grid(axis="both", color=GRID, linewidth=0.5)
    axis.set_title(title, fontsize=LOOK["axis"], color=INK)
    axis.set_xlabel("epoch", fontsize=LOOK["axis"], color=INK)
    axis.set_ylabel(ylabel, fontsize=LOOK["axis"], color=INK)
    axis.tick_params(colors=INK, labelsize=LOOK["tick"], length=2.5, pad=2)

    for side in ("top", "right"):
        axis.spines[side].set_visible(False)

    for side in ("left", "bottom"):
        axis.spines[side].set_color(AXIS)


def make_figure(runs: dict, panels: tuple, results_directory: Path, output_path: Path):
    figure, axes = plt.subplots(1, len(panels), figsize=(5.5, 2.05))
    figure.patch.set_facecolor(SURFACE)

    for axis, (name, ylabel, title) in zip(axes, panels):
        for label, run_name in runs.items():
            curves = load_curves(results_directory / run_name)
            draw_curve(axis, curves["epoch"], curves[name], label)

        style_axis(axis, title, ylabel)

    handles, labels = axes[0].get_legend_handles_labels()
    legend_columns = min(len(handles), 4)
    legend_rows = int(np.ceil(len(handles) / legend_columns))
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=legend_columns,
        frameon=False,
        fontsize=LOOK["legend"],
        handlelength=2.2,
        columnspacing=1.4,
        labelcolor=INK,
    )
    figure.subplots_adjust(
        left=0.085,
        right=0.995,
        top=0.88,
        bottom=0.18 + 0.1 * legend_rows,
        wspace=0.42,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, facecolor=SURFACE)
    plt.close(figure)
    print(output_path, flush=True)


def written_runs(runs: dict, results_directory: Path):
    available = {}

    for label, run_name in runs.items():
        if (results_directory / run_name / "metrics.jsonl").exists():
            available[label] = run_name

    missing = sorted(set(runs) - set(available))

    if missing:
        print(f"missing runs, skipped: {', '.join(missing)}", flush=True)

    return available


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--long-tail-epochs", "--long_tail_epochs", type=int, default=2000)
    parser.add_argument("--figure", choices=("both", "2", "6"), default="both")
    arguments = parser.parse_args()

    cifar10_runs = {
        label: run_name.format(epochs=arguments.epochs)
        for label, run_name in CIFAR10_RUNS.items()
    }
    long_tail_runs = {
        label: run_name.format(epochs=arguments.long_tail_epochs)
        for label, run_name in LONG_TAIL_RUNS.items()
    }

    if arguments.figure in ("both", "2"):
        available_runs = written_runs(cifar10_runs, arguments.results)

        if available_runs:
            make_figure(
                available_runs,
                FIGURE_2_PANELS,
                arguments.results,
                arguments.figures / "figure2_cifar10.png",
            )

    if arguments.figure in ("both", "6"):
        available_runs = written_runs(long_tail_runs, arguments.results)

        if available_runs:
            make_figure(
                available_runs,
                FIGURE_6_PANELS,
                arguments.results,
                arguments.figures / "figure6_cifar100_lt.png",
            )


if __name__ == "__main__":
    main()
