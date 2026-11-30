"""Run the 10-epoch Theta trace for every scheme; write one row per (epoch, scheme).

python -m sim.run_epochs --config configs/laptop5.yaml [--num-devices M] [--tau-ms T] [--out path]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import load_config
from sim.channel import device_rates
from sim.optimizer import Evaluator, optimize
from sim.profiles import load_profiles
from sim.schemes import SCHEMES

COLS = ["PB", "PT", "NB", "CB", "NT", "CT"]


def offsets(cfg, num_devices, tau_ms):
    if cfg["workload"]["arrival_phase"] == "synchronized":
        return None
    return np.random.default_rng([cfg["seed"], 1_000_000]).uniform(0, tau_ms, num_devices)


def run(cfg, num_devices, tau_ms, prof=None):
    w, m = cfg["workload"], cfg["model"]
    prof = prof or load_profiles(cfg)
    ev = Evaluator(prof, num_devices, tau_ms, w["epoch_seconds"] * 1e3,
                   device_rates(num_devices, cfg["channel"], cfg["seed"]),
                   m["num_units"], m["pb_max"], offsets(cfg, num_devices, tau_ms))
    prev = {s: None for s in cfg["schemes"]}
    rows = []
    for r in pd.read_csv(w["theta_trace"]).itertuples():
        for s in cfg["schemes"]:
            b = optimize(ev, r.theta_E, r.theta_R, prev[s], SCHEMES[s], cfg)
            c = dict(zip(COLS, b["config"]))
            prev[s] = (c["PB"], c["PT"], c["NB"], c["NT"])
            rows.append({"epoch": r.epoch, "theta_E": r.theta_E, "theta_R": r.theta_R, "scheme": s, **c,
                         **{k: b[k] for k in ("J1", "J2", "cost", "Ezeta_ms", "norm_latency", "feasible")}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--num-devices", type=int)
    ap.add_argument("--tau-ms", type=float)
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = load_config(a.config)
    M = a.num_devices or cfg["workload"]["num_devices"]
    tau = a.tau_ms or cfg["workload"]["tau_ms"]
    out = Path(a.out or f"results/epochs_{cfg['name']}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df = run(cfg, M, tau)
    df.insert(0, "tau_ms", tau)
    df.insert(0, "num_devices", M)
    df.to_csv(out, index=False, float_format="%.4f")
    print(df.pivot(index="epoch", columns="scheme", values="norm_latency").round(2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
