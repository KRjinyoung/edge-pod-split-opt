"""Measured latency profiles -> stage service times (ms) and intermediate sizes (bytes)."""
import numpy as np
import pandas as pd


class Profiles:
    """stage_time(start, end, cores, device) = time to run units start+1..end.

    device "mobile": sum of RPi per-unit times (no corrections; ranges were measured on the laptop only).
    device "server": sum of laptop per-unit times at `cores` x range_factor x interference_factor.
    """

    def __init__(self, device_csv, server_csv, sizes_csv, statistic="median_ms",
                 range_factor=1.0, interference_factor=1.0):
        dev = pd.read_csv(device_csv).sort_values("unit")
        self.mobile_cum = np.concatenate([[0.0], dev[statistic].cumsum().to_numpy()])
        srv = pd.read_csv(server_csv)
        self.server_cum = {c: np.concatenate([[0.0], g.sort_values("unit")[statistic].cumsum().to_numpy()])
                           for c, g in srv.groupby("cores")}
        self.server_factor = range_factor * interference_factor
        self.size_bytes = pd.read_csv(sizes_csv).sort_values("p")["bytes_fp32"].to_numpy()

    def stage_time(self, start, end, cores, device):
        if end == start:
            return 0.0
        if not 0 <= start < end:
            raise ValueError(f"bad range ({start}, {end})")
        if device == "mobile":
            if end >= len(self.mobile_cum):
                raise ValueError(f"mobile profile covers units 1..{len(self.mobile_cum) - 1}, got end={end}")
            return float(self.mobile_cum[end] - self.mobile_cum[start])
        if device == "server":
            cum = self.server_cum[cores]
            return float(cum[end] - cum[start]) * self.server_factor
        raise ValueError(device)


def load_profiles(cfg):
    p, c = cfg["profiles"], cfg["correction"]
    return Profiles(p["device"], p["server"], p["sizes"], p["statistic"],
                    c["range_factor"], c["interference_factor"])
