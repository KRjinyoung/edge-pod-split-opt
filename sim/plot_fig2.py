"""Fig. 2-style 9 panels (normalized latency, J1, J2, PB, PT, NB, CB, NT, CT vs epoch) + config table.

python -m sim.plot_fig2 --input results/epochs_laptop5.csv
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# fixed categorical order (dataviz reference palette, slots 1-4); markers carry identity without color
STYLE = {"proposed": ("#257de0", "o", "Proposed"), "fo": ("#f47230", "s", "FO"),
         "ssp": ("#00b894", "^", "SSP"), "tsp": ("#f2a600", "D", "TSP")}
PANELS = [("norm_latency", "Normalized latency E[ζ]/τ"), ("J1", "J1 (core cost)"), ("J2", "J2 (cold start)"),
          ("PB", "PB"), ("PT", "PT"), ("NB", "NB"), ("CB", "CB"), ("NT", "NT"), ("CT", "CT")]


def plot(df, out):
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True)
    for ax, (col, title) in zip(axes.flat, PANELS):
        for i, (s, g) in enumerate(df.groupby("scheme", sort=False)):
            color, marker, label = STYLE[s]
            # small x-dodge so identical schemes stay visible
            ax.plot(g.epoch + (i - 1.5) * 0.08, g[col], color=color, marker=marker, ms=6, lw=2, label=label)
        if col == "norm_latency":
            ax.axhline(1, color="#888", lw=1, ls="--")
            if df[col].max() > 20:
                ax.set_yscale("log")
        ax.set_title(title, fontsize=11)
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(range(1, df.epoch.max() + 1))
    for ax in axes[-1]:
        ax.set_xlabel("epoch")
    h, l = axes.flat[0].get_legend_handles_labels()
    M, tau = df.num_devices.iloc[0], df.tau_ms.iloc[0]
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"M = {M}, τ = {tau:g} ms", y=0.955, fontsize=11, color="#555")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)


def table(df):
    t = df.assign(config=df[["PB", "PT", "NB", "CB", "NT", "CT"]].astype(str).agg(",".join, axis=1)
                  + df.feasible.map({True: "", False: " !"}) + " L=" + df.norm_latency.round(2).astype(str))
    return t.pivot(index=["epoch", "theta_E", "theta_R"], columns="scheme", values="config")[list(
        s for s in STYLE if s in set(df.scheme))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    inp = Path(a.input)
    df = pd.read_csv(inp)
    out = Path(a.out or f"results/figures/fig2_{inp.stem.removeprefix('epochs_')}.png")
    plot(df, out)
    tab = table(df)
    tab.to_csv(inp.with_name(inp.name.replace("epochs_", "configs_", 1)))
    print(tab.to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
