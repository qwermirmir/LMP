#!/usr/bin/env python3

from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results/tables/lmp_low_mode_similarity_cfg401_cfg405_k157.csv"
OUTPUT = ROOT / "results/plots/lmp_low_mode_similarity_cfg401_cfg405_k157"


def main() -> None:
    configs = {"cfg401": [], "cfg405": []}
    with TABLE.open(newline="") as handle:
        for row in csv.DictReader(handle):
            for label in configs:
                if row["comparison"] == f"lmp_vs_exact_{label}":
                    configs[label].append(row)
    if any(len(rows) != 6 for rows in configs.values()):
        raise RuntimeError("expected six LMP-vs-exact rows for cfg401 and cfg405")

    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 13,
            "legend.fontsize": 11,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    x = np.arange(1, 7)
    width = 0.36
    colors = {"cfg401": "#4c78a8", "cfg405": "#f58518"}

    for offset, (label, rows) in zip((-width / 2, width / 2), configs.items()):
        axes[0].bar(
            x + offset,
            [float(row["per_mode_capture"]) for row in rows],
            width,
            label=label,
            color=colors[label],
        )
        axes[1].bar(
            x + offset,
            [float(row["singular_value"]) for row in rows],
            width,
            label=label,
            color=colors[label],
        )

    axes[0].set_title("Capture of exact low modes")
    axes[0].set_ylabel(r"$\|Q_{\mathrm{LMP}}^\dagger q_i\|_2^2$")
    axes[1].set_title("Principal subspace similarity")
    axes[1].set_ylabel(r"$\sigma_i(Q_{\mathrm{exact}}^\dagger Q_{\mathrm{LMP}})$")
    for axis in axes:
        axis.set_xlabel("Mode index")
        axis.set_xticks(x)
        axis.set_ylim(0.0, 0.46)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False)

    fig.suptitle(
        r"LMP vectors vs. six lowest modes of $D^\dagger D$ "
        r"($\kappa=0.157$, residual $<10^{-10}$)",
        fontsize=15,
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=240)
    fig.savefig(OUTPUT.with_suffix(".pdf"))
    print(f"wrote {OUTPUT.with_suffix('.png')}")
    print(f"wrote {OUTPUT.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
