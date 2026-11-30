"""Interference: same unit range in several pinned processes at once vs one alone.

    python -m profiling.interference --config configs/laptop5.yaml

Scenario [c, n]: n processes, process k pinned to CPUs k*c..k*c+c-1 (CPUs 0..9 = edge 0-4, regional 5-9).
alone  = process 0 by itself; concurrent = all n started together (shared start time after warmup).
factor = concurrent median / alone median, per process. Outputs data/interference.csv.
"""
import argparse
import csv
import json
import os
import statistics
import sys
import tempfile
import time


def worker(cfg, start, end, t_go, ckpt, out):
    import torch
    from torchvision.models import vgg19

    from common.split_vgg import submodel, units
    pc = cfg["profiling"]
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    # weights mmap'd from one file: all workers share the page cache (10 private copies would OOM WSL)
    with torch.device("meta"):
        model = vgg19()
    model.load_state_dict(torch.load(ckpt, mmap=True, weights_only=True), assign=True)
    us = units(model.eval())
    torch.manual_seed(0)
    x = torch.randn(1, *cfg["model"]["input_shape"])
    with torch.inference_mode():
        for u in us[:start]:
            x = u(x)
        m = submodel(us, start, end)
        for _ in range(pc["warmup"]):
            m(x)
        while time.time() < t_go:
            time.sleep(0.005)
        ts = []
        for _ in range(pc["interference_reps"]):
            t0 = time.perf_counter_ns()
            m(x)
            ts.append((time.perf_counter_ns() - t0) / 1e6)
    with open(out, "w") as f:
        json.dump({"median_ms": statistics.median(ts), "cpus": sorted(os.sched_getaffinity(0))}, f)


def run(cfg_path, start, end, cpu_sets, tmp, tag):
    """Start one worker per CPU set with a common go-time; return their medians."""
    from profiling.measure import pinned_popen
    t_go = time.time() + 30 + 5 * len(cpu_sets)  # model load + warmup headroom
    outs = [os.path.join(tmp, f"{tag}_{k}.json") for k in range(len(cpu_sets))]
    ps = [pinned_popen([sys.executable, "-m", "profiling.interference", "--config", cfg_path,
                        "--worker", str(start), str(end), str(t_go), os.path.join(tmp, "w.pt"), o], cpus)
          for o, cpus in zip(outs, cpu_sets)]
    if any([p.wait() for p in ps]):
        raise SystemExit(f"worker failed ({tag})")
    res = []
    for o in outs:
        with open(o) as f:
            res.append(json.load(f)["median_ms"])
    return res


def main():
    from common.config import load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="data/interference.csv")
    ap.add_argument("--worker", nargs=5, help=argparse.SUPPRESS)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.worker:
        s, e, t_go, ckpt, out = args.worker
        return worker(cfg, int(s), int(e), float(t_go), ckpt, out)

    import torch
    from torchvision.models import VGG19_Weights
    pc, rows = cfg["profiling"], []
    with tempfile.TemporaryDirectory() as tmp:
        # re-save in zipfile format so workers can mmap it (the hub .pth is legacy format)
        torch.save(VGG19_Weights.IMAGENET1K_V1.get_state_dict(progress=False), os.path.join(tmp, "w.pt"))
        for start, end in pc["interference_ranges"]:
            for c, n in pc["interference_scenarios"]:
                sets = [range(k * c, k * c + c) for k in range(n)]
                alone = run(args.config, start, end, sets[:1], tmp, "alone")[0]
                conc = run(args.config, start, end, sets, tmp, "conc")
                for k, v in enumerate(conc):
                    rows.append({"start": start, "end": end, "cores": c, "processes": n, "proc": k,
                                 "alone_ms": alone, "concurrent_ms": v, "factor": v / alone})
                fs = [v / alone for v in conc]
                print(f"range ({start},{end}) {n}x{c} cores: alone {alone:.1f} ms, "
                      f"factor mean {statistics.fmean(fs):.3f} max {max(fs):.3f}", flush=True)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"overall mean factor {statistics.fmean(r['factor'] for r in rows):.3f} "
          f"-> correction.interference_factor\nwrote {args.out}")


if __name__ == "__main__":
    main()
