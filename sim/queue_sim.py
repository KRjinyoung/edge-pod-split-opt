"""Frame-level event simulation of head -> transmit -> body -> tail.

- Device m generates frame f at gen[m, f] = f*tau + offset[m].
- head: per-device FIFO, 1 server.  transmit: per-device FIFO, service = bytes*8/lambda_m.
- body: NB pods, tail: NT pods. Each arrival goes to the pod with the fewest jobs in system (JSQ,
  ties -> earliest free pod, then lowest index); FIFO within a pod.
  Service time is identical for every job of a stage, so jobs in system at t = ceil((free - t) / S).
- An empty stage (S = 0 or N = 0) passes frames through unchanged.
- Queues start empty every call (one epoch); every frame generated in [0, duration) runs to completion.
All times in ms.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _pods_stage(arrive, service, n_pods):
    """FIFO pods with JSQ dispatch. Returns (start, end) per job."""
    n = arrive.shape[0]
    start = arrive.copy()
    end = arrive.copy()
    if n_pods == 0 or service == 0.0:
        return start, end
    order = np.argsort(arrive, kind="mergesort")
    free = np.zeros(n_pods)
    for idx in order:
        t = arrive[idx]
        best, best_q, best_free = 0, 1 << 60, np.inf
        for k in range(n_pods):
            q = int(np.ceil(max(free[k] - t, 0.0) / service - 1e-9))
            if q < best_q or (q == best_q and free[k] < best_free):
                best, best_q, best_free = k, q, free[k]
        s = max(t, free[best])
        start[idx] = s
        end[idx] = s + service
        free[best] = s + service
    return start, end


@njit(cache=True)
def _simulate(gen, head_ms, tx_ms, body_ms, nb, tail_ms, nt):
    m_dev, n_f = gen.shape
    n = m_dev * n_f
    head_s, head_e = np.empty(n), np.empty(n)
    tx_s, tx_e = np.empty(n), np.empty(n)
    for m in range(m_dev):
        h_free, t_free = -np.inf, -np.inf
        for f in range(n_f):
            i = m * n_f + f
            head_s[i] = max(gen[m, f], h_free)
            head_e[i] = head_s[i] + head_ms
            h_free = head_e[i]
            tx_s[i] = max(head_e[i], t_free)
            tx_e[i] = tx_s[i] + tx_ms[m]
            t_free = tx_e[i]
    body_s, body_e = _pods_stage(tx_e, body_ms, nb)
    tail_s, tail_e = _pods_stage(body_e, tail_ms, nt)
    return head_s, head_e, tx_s, tx_e, body_s, body_e, tail_s, tail_e


def simulate_times(gen, head_ms, tx_ms, body_ms, nb, tail_ms, nt):
    """Low-level: explicit service times. gen (M, F) ms, tx_ms (M,) ms. Returns dict of (M*F,) arrays."""
    gen = np.ascontiguousarray(gen, dtype=np.float64)
    tx_ms = np.ascontiguousarray(tx_ms, dtype=np.float64)
    hs, he, ts, te, bs, be, ls, le = _simulate(gen, float(head_ms), tx_ms, float(body_ms), int(nb),
                                               float(tail_ms), int(nt))
    g = gen.ravel()
    return {
        "gen": g, "zeta": le - g,
        "head_wait": hs - g, "head": he - hs,
        "tx_wait": ts - he, "tx": te - ts,
        "body_wait": bs - te, "body": be - bs,
        "tail_wait": ls - be, "tail": le - ls,
    }


def check_config(pb, pt, nb, cb, nt, ct, num_units, pb_max):
    if not (0 <= pb <= pb_max and pb <= pt <= num_units):
        raise ValueError(f"bad split ({pb}, {pt})")
    for has, n, c, name in ((pt > pb, nb, cb, "body"), (pt < num_units, nt, ct, "tail")):
        if has and (n < 1 or c < 1):
            raise ValueError(f"{name} exists but N={n}, C={c}")
        if not has and (n, c) != (0, 0):
            raise ValueError(f"no {name} but N={n}, C={c}")


def gen_times(num_devices, tau_ms, duration_ms, offsets_ms=None):
    """Frame generation times (M, F): F = frames with f*tau < duration (offset < tau keeps F fixed)."""
    n_f = int(np.ceil(duration_ms / tau_ms))
    off = np.zeros(num_devices) if offsets_ms is None else np.asarray(offsets_ms, dtype=float)
    return off[:, None] + tau_ms * np.arange(n_f)[None, :]


def simulate(pb, pt, nb, cb, nt, ct, num_devices, tau_ms, duration_ms, rates_bps, prof,
             num_units=45, pb_max=15, offsets_ms=None):
    """One epoch for configuration (PB, PT, NB, CB, NT, CT). Returns simulate_times() dict."""
    check_config(pb, pt, nb, cb, nt, ct, num_units, pb_max)
    tx_ms = prof.size_bytes[pb] * 8.0 / np.asarray(rates_bps, dtype=float)[:num_devices] * 1e3
    return simulate_times(
        gen_times(num_devices, tau_ms, duration_ms, offsets_ms),
        prof.stage_time(0, pb, None, "mobile"),
        tx_ms,
        prof.stage_time(pb, pt, cb, "server") if pt > pb else 0.0, nb,
        prof.stage_time(pt, num_units, ct, "server") if pt < num_units else 0.0, nt)
