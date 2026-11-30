"""Uplink rate per device: lambda = B log2(1 + p g / sigma^2), g = 10^(-PL/10),
PL = 128.1 + 37.6 log10(d_km) + X, X ~ N(0, shadowing_db), d ~ U(d_min, d_max).

Device m draws (d, X) from its own stream rng([seed, m]), so device m has the same channel for any M.
"""
import numpy as np


def sample_devices(num_devices, ch, seed):
    """Return (distance_m, shadowing_db) arrays of length num_devices."""
    d, x = np.empty(num_devices), np.empty(num_devices)
    for m in range(num_devices):
        rng = np.random.default_rng([seed, m])
        d[m] = rng.uniform(*ch["distance_m"])
        x[m] = rng.normal(0.0, ch["shadowing_db"])
    return d, x


def rate_bps(distance_m, shadowing_db, ch):
    pl_db = 128.1 + 37.6 * np.log10(np.asarray(distance_m) / 1000.0) + np.asarray(shadowing_db)
    snr = float(ch["tx_power_w"]) * 10.0 ** (-pl_db / 10.0) / float(ch["noise_power_w"])
    return float(ch["bandwidth_hz"]) * np.log2(1.0 + snr)


def device_rates(num_devices, ch, seed):
    return rate_bps(*sample_devices(num_devices, ch, seed), ch)
