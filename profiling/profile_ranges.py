"""Range correction: measure random unit ranges directly vs the sum of per-unit medians.

    python -m profiling.profile_ranges --config configs/laptop5.yaml

ratio = measured(units i+1..j) / sum(data/laptop.csv median_ms over those units), same cores.
Each core count runs in a fresh pinned child (same CPUs as profile_laptop).
Outputs data/range_correction.csv and prints the mean factor (-> correction.range_factor).
"""
import argparse
import csv
import json
import os
import random
import sys
import tempfile

import pandas as pd


def sample_ranges(n, num_units, seed):
    pairs = [(i, j) for i in range(num_units) for j in range(i + 2, num_units + 1)]
    return sorted(random.Random(seed).sample(pairs, n))


def child(cfg, ranges, out):
    import torch

    from common.split_vgg import load_vgg19, submodel, units
    from profiling.measure import time_fn
    pc = cfg["profiling"]
    c = len(os.sched_getaffinity(0))
    torch.set_num_threads(c)
    us = units(load_vgg19(pretrained=True))
    torch.manual_seed(0)
    xs = [torch.randn(1, *cfg["model"]["input_shape"])]
    with torch.inference_mode():
        for u in us[:-1]:
            xs.append(u(xs[-1]))
    res = []
    for k, (i, j) in enumerate(ranges, 1):
        s = time_fn(submodel(us, i, j), xs[i], pc["warmup"], pc["reps"])
        res.append({"i": i, "j": j, "cores": c, "measured_ms": s["median_ms"]})
        print(f"\r  cores={c} range {k}/{len(ranges)} ({i},{j}) {s['median_ms']:.1f} ms", end="", flush=True)
    print()
    with open(out, "w") as f:
        json.dump(res, f)


def main():
    from common.config import load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--laptop", default="data/laptop.csv")
    ap.add_argument("--out", default="data/range_correction.csv")
    ap.add_argument("--child-out", help=argparse.SUPPRESS)
    args = ap.parse_args()
    cfg = load_config(args.config)
    pc = cfg["profiling"]
    ranges = sample_ranges(pc["range_samples"], cfg["model"]["num_units"], cfg["seed"])
    if args.child_out:
        return child(cfg, ranges, args.child_out)

    from profiling.measure import pinned_popen
    first, rows = pc["laptop_first_core"], []
    with tempfile.TemporaryDirectory() as tmp:
        for c in pc["range_cores"]:
            part = os.path.join(tmp, f"{c}.json")
            p = pinned_popen([sys.executable, "-m", "profiling.profile_ranges", "--config", args.config,
                              "--child-out", part], range(first, first + c))
            if p.wait():
                raise SystemExit(f"child for {c} cores failed")
            with open(part) as f:
                rows += json.load(f)

    lap = pd.read_csv(args.laptop).set_index(["cores", "unit"])["median_ms"]
    for r in rows:
        r["sum_ms"] = sum(lap[(r["cores"], u)] for u in range(r["i"] + 1, r["j"] + 1))
        r["ratio"] = r["measured_ms"] / r["sum_ms"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["i", "j", "cores", "measured_ms", "sum_ms", "ratio"])
        w.writeheader()
        w.writerows(rows)
    df = pd.DataFrame(rows)
    print(df.groupby("cores").ratio.describe()[["mean", "50%", "min", "max"]].round(3))
    print(f"mean range factor: {df.ratio.mean():.3f}  (time-weighted: "
          f"{df.measured_ms.sum() / df.sum_ms.sum():.3f}) -> correction.range_factor")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
