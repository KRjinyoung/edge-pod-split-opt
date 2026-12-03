"""Fig. 2 in the paper's own layout and style (BigComp 2026): 3x3 panels
(a) J1 (b) J2 (c) normalized latency (d) PB (e) PT (f) NB (g) NT (h) CB (i) CT,
MATLAB default colors, open markers, serif font, legend at the bottom.

python -m sim.plot_paper_fig2 --input results/epochs_laptop5.csv --out results/figures/paper_fig2_M4.png

PB/PT use this repo's indexing (PB = 0 means no device computation; the paper writes it as PB = 1).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# legend order of the paper; drawn in reverse so Proposed sits on top where schemes coincide
SCHEMES = [("proposed", "Proposed", "#0072BD", "o"), ("fo", "FO", "#7E2F8E", "^"),
           ("tsp", "TSP", "#EDB120", "D"), ("ssp", "SSP", "#D95319", "s")]
PANELS = [("J1", r"$J_1$"), ("J2", r"$J_2$"), ("norm_latency", "Normalized Lat."),
          ("PB", r"$P_B$"), ("PT", r"$P_T$"), ("NB", r"$N_B$"),
          ("NT", r"$N_T$"), ("CB", r"$C_B$"), ("CT", r"$C_T$")]


def plot(df, out):
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 13})
    fig, axes = plt.subplots(3, 3, figsize=(15, 7.2))
    for k, (ax, (col, label)) in enumerate(zip(axes.flat, PANELS)):
        for s, name, color, marker in reversed(SCHEMES):
            g = df[df.scheme == s].sort_values("epoch")
            ax.plot(g.epoch, g[col], color=color, marker=marker, ms=7, mfc="none", mew=1.4, lw=1.6, label=name)
        ax.set_xlim(1, df.epoch.max())
        ax.set_xticks(range(2, df.epoch.max() + 1, 2))
        ax.set_ylabel(label)
        if col == "norm_latency":
            ax.set_ylim(bottom=0)
        ax.set_xlabel(f"Configuration Epoch\n({'abcdefghi'[k]})", linespacing=1.3)
        ax.grid(color="#d9d9d9", lw=0.6)
        ax.tick_params(direction="in", top=True, right=True)
    h, l = axes.flat[0].get_legend_handles_labels()
    order = [l.index(name) for _, name, _, _ in SCHEMES]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=4, frameon=False,
               handlelength=2.2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.6)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plot(pd.read_csv(a.input), Path(a.out))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
