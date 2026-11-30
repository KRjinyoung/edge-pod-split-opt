"""Shared timing + metadata helpers for profile_laptop / profile_rpi."""
import os
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone

import torch


def time_fn(fn, x, warmup, reps):
    """Run fn(x) warmup+reps times; return per-call stats in ms."""
    with torch.inference_mode():
        for _ in range(warmup):
            fn(x)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter_ns()
            fn(x)
            ts.append((time.perf_counter_ns() - t0) / 1e6)
    return {
        "median_ms": statistics.median(ts),
        "p95_ms": statistics.quantiles(ts, n=20)[18],
        "mean_ms": statistics.fmean(ts),
        "std_ms": statistics.stdev(ts),
    }


def pinned_popen(cmd, cpus, **kw):
    """Start cmd pinned to cpus from exec, so every torch/OpenMP worker inherits the mask.
    (Pinning only the main thread after torch started its pool lets workers float.)"""
    cpus = set(cpus)
    return subprocess.Popen(cmd, env=os.environ | {"OMP_NUM_THREADS": str(len(cpus))},
                            preexec_fn=lambda: os.sched_setaffinity(0, cpus), **kw)


def _sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def thermal():
    """Temperature/throttle snapshot. vcgencmd on the RPi, thermal_zone files elsewhere (often absent in WSL)."""
    out = {"vcgencmd_temp": _sh(["vcgencmd", "measure_temp"]),
           "vcgencmd_throttled": _sh(["vcgencmd", "get_throttled"])}
    zones = {}
    for z in sorted(os.listdir("/sys/class/thermal")) if os.path.isdir("/sys/class/thermal") else []:
        try:
            with open(f"/sys/class/thermal/{z}/temp") as f:
                zones[z] = int(f.read()) / 1000
        except OSError:
            pass
    out["thermal_zones_c"] = zones
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") as f:
            out["governor"] = f.read().strip()
    except OSError:
        out["governor"] = None
    return out


def base_meta():
    cpu_model = None
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.split(":")[0].strip() in ("model name", "Model", "CPU part"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_config_parallel": torch.__config__.parallel_info().splitlines()[:6],
        "cpu_model": cpu_model,
        "lscpu": _sh(["lscpu"]),
        "os_cpu_count": os.cpu_count(),
    }
