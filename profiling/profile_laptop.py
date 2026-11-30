"""Per-unit VGG-19 latency on the laptop (WSL2) for 1..5 cores.

    python -m profiling.profile_laptop --config configs/laptop5.yaml

Each core count c runs in a fresh child process pinned to CPUs {first..first+c-1} from exec
(so every torch/OpenMP worker thread inherits the mask) with torch.set_num_threads(c).
Pinning only the main thread after torch has started its pool lets workers float over all CPUs.
Each unit's input is the real output of the units before it.
Outputs data/laptop.csv and data/laptop_meta.json.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time

FIELDS = ["unit", "cores", "median_ms", "p95_ms", "mean_ms", "std_ms"]


def measure_one(cfg, out):
    """Child: measure all units with the CPUs this process was started on."""
    import torch

    from common.split_vgg import load_vgg19, units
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
        t0 = time.perf_counter()
        for u, x in zip(us, xs):
            u(x)
        print(f"cores={c}: estimated {(time.perf_counter() - t0) * (pc['warmup'] + pc['reps']) / 60:.1f} min",
              flush=True)

    rows, t_start = [], time.perf_counter()
    for i, (u, x) in enumerate(zip(us, xs), start=1):
        s = time_fn(u, x, pc["warmup"], pc["reps"])
        rows.append({"unit": i, "cores": c, **s})
        el = time.perf_counter() - t_start
        print(f"\r  cores={c} unit {i:2d}/{len(us)} median={s['median_ms']:.2f} ms"
              f"  left ~{el / i * (len(us) - i) / 60:.1f} min", end="", flush=True)
    print()
    with open(out, "w") as f:
        json.dump({"rows": rows, "cpus": sorted(os.sched_getaffinity(0)),
                   "torch_threads": torch.get_num_threads()}, f)


def main():
    from common.config import load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="data/laptop.csv")
    ap.add_argument("--child-out", help=argparse.SUPPRESS)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.child_out:
        return measure_one(cfg, args.child_out)

    from profiling.measure import base_meta, thermal
    pc = cfg["profiling"]
    first = pc["laptop_first_core"]
    meta = base_meta() | {"warmup": pc["warmup"], "reps": pc["reps"], "thermal_before": thermal(),
                          "runs": []}
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for c in pc["laptop_cores"]:
            cpus = set(range(first, first + c))
            part = os.path.join(tmp, f"{c}.json")
            subprocess.run([sys.executable, "-m", "profiling.profile_laptop", "--config", args.config,
                            "--child-out", part],
                           check=True, env=os.environ | {"OMP_NUM_THREADS": str(c)},
                           preexec_fn=lambda cpus=cpus: os.sched_setaffinity(0, cpus))
            with open(part) as f:
                r = json.load(f)
            rows += r.pop("rows")
            meta["runs"].append({"cores": c, **r})

    meta["thermal_after"] = thermal()
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(args.out.replace(".csv", "_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
