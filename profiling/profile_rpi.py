"""Per-unit VGG-19 head latency on the Raspberry Pi 4B (units 1..pb_max only, no classifier weights).

Runs ON the RPi (scripts/rpi_profile.sh copies the code and fetches results):
    python -m profiling.profile_rpi --config configs/laptop5.yaml
Outputs rpi.csv and rpi_meta.json in the current directory.
"""
import argparse
import csv
import json

import torch

from common.config import load_config
from common.split_vgg import load_head
from profiling.measure import base_meta, thermal, time_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="rpi.csv")
    ap.add_argument("--weights", help="head state_dict saved on the laptop (skips the 548 MB download)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    pc, k = cfg["profiling"], cfg["model"]["pb_max"]

    torch.set_num_threads(pc["rpi_threads"])
    sd = torch.load(args.weights) if args.weights else None
    head = load_head(k, state_dict=sd, pretrained=True)
    meta = base_meta() | {"warmup": pc["warmup"], "reps": pc["reps"], "units": k,
                          "torch_threads": torch.get_num_threads(), "thermal_before": thermal()}

    torch.manual_seed(0)
    x = torch.randn(1, *cfg["model"]["input_shape"])
    rows = []
    for i, u in enumerate(head, start=1):
        s = time_fn(u, x, pc["warmup"], pc["reps"])
        rows.append({"unit": i, **s})
        print(f"unit {i:2d}: median {s['median_ms']:.2f} ms  p95 {s['p95_ms']:.2f} ms", flush=True)
        with torch.inference_mode():
            x = u(x)

    meta["thermal_after"] = thermal()
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["unit", "median_ms", "p95_ms", "mean_ms", "std_ms"])
        w.writeheader()
        w.writerows(rows)
    with open(args.out.replace(".csv", "_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
