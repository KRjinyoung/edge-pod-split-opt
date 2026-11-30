"""M x tau sweep and sensitivity runs over the 10-epoch trace.

python -m sim.sweep --config configs/laptop5.yaml                 # grid -> results/sweep_<name>.csv
python -m sim.sweep --config configs/laptop5.yaml --sensitivity   # cfg.sensitivity at workload M, tau
"""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from common.config import load_config
from sim.run_epochs import COLS, run


def summarize(df):
    """One row per scheme: feasible epochs, epochs it misses tau while Proposed meets it, extra cost over
    Proposed on epochs where both meet tau, mean cost/latency, distinct configs."""
    any_feasible = df.groupby("epoch").feasible.any()
    p = df[df.scheme == "proposed"].set_index("epoch")
    out = []
    for s, g in df.groupby("scheme", sort=False):
        g = g.set_index("epoch")
        both = g.feasible & p.feasible
        out.append({"scheme": s, "feasible_epochs": int(g.feasible.sum()),
                    "solvable_epochs": int(any_feasible.sum()),
                    "misses_where_proposed_meets": int((p.feasible & ~g.feasible).sum()),
                    "extra_cost_vs_proposed": float((g.cost - p.cost)[both].sum()),
                    "mean_cost": g.cost.mean(), "mean_norm_latency": g.norm_latency.mean(),
                    "max_norm_latency": g.norm_latency.max(),
                    "distinct_configs": len(set(map(tuple, g[COLS].values)))})
    return out


def _grid_point(args):
    cfg, M, tau = args
    return [{"num_devices": M, "tau_ms": tau, **r} for r in summarize(run(cfg, M, tau))]


def _set(cfg, dotted, value):
    d = cfg
    *path, last = dotted.split(".")
    for k in path:
        d = d[k]
    d[last] = value


def _variant(args):
    cfg, name, overrides = args
    cfg = copy.deepcopy(cfg)
    for k, v in overrides.items():
        _set(cfg, k, v)
    M, tau = cfg["workload"]["num_devices"], cfg["workload"]["tau_ms"]
    df = run(cfg, M, tau)
    return name, df, [{"variant": name, "num_devices": M, "tau_ms": tau, **r} for r in summarize(df)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = load_config(a.config)
    Path("results").mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        if a.sensitivity:
            jobs = [(cfg, "base", {})] + [(cfg, v["name"], v["set"]) for v in cfg["sensitivity"]]
            rows, epochs = [], []
            for name, df, r in ex.map(_variant, jobs):
                rows += r
                epochs.append(df.assign(variant=name))
            out = Path(f"results/sensitivity_{cfg['name']}.csv")
            pd.concat(epochs).to_csv(out.with_name(f"sensitivity_epochs_{cfg['name']}.csv"),
                                     index=False, float_format="%.4f")
        else:
            sw = cfg["sweep"]
            jobs = [(cfg, M, tau) for M in sw["num_devices"] for tau in sw["tau_ms"]]
            rows = [r for rs in ex.map(_grid_point, jobs) for r in rs]
            out = Path(f"results/sweep_{cfg['name']}.csv")
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False, float_format="%.4f")
    print(res.to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
