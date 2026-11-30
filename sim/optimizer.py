"""Exhaustive search over (PB, PT, NB, CB, NT, CT) for one epoch.

Rule: among candidates with E[zeta] <= tau minimize w1*J1 + w2*J2; if none, minimize E[zeta] (tie -> cost).
Remaining ties break on the configuration tuple (deterministic).
"""
from sim.cost import capacity_ok, j1, j2
from sim.queue_sim import simulate


class Evaluator:
    """E[zeta] per configuration for one workload (M, tau, rates, ...); cached across epochs and schemes."""

    def __init__(self, prof, num_devices, tau_ms, duration_ms, rates_bps, num_units, pb_max, offsets_ms=None):
        self.args = (num_devices, tau_ms, duration_ms, rates_bps, prof)
        self.kw = {"num_units": num_units, "pb_max": pb_max, "offsets_ms": offsets_ms}
        self.num_units, self.pb_max, self.tau_ms = num_units, pb_max, tau_ms
        self.cache = {}

    def ezeta(self, c):
        if c not in self.cache:
            self.cache[c] = float(simulate(*c, *self.args, **self.kw)["zeta"].mean())
        return self.cache[c]


def stage_options(exists, avail):
    """(N, C) choices for one stage: (0, 0) if the stage is empty, else N, C >= 1 with N*C <= avail."""
    if not exists:
        return [(0, 0)]
    return [(n, c) for n in range(1, avail + 1) for c in range(1, avail // n + 1)]


def candidates(num_units, pb_max, avail_e, avail_r):
    for pb in range(pb_max + 1):
        for pt in range(pb, num_units + 1):
            for nb, cb in stage_options(pt > pb, avail_e):
                for nt, ct in stage_options(pt < num_units, avail_r):
                    yield (pb, pt, nb, cb, nt, ct)


def optimize(ev, theta_e, theta_r, prev, keep, cfg):
    """Best configuration for one epoch. prev = (PB, PT, NB, NT) or None; keep = scheme filter."""
    cap_e, cap_r = cfg["capacity"]["edge_max_cores"], cfg["capacity"]["regional_max_cores"]
    k = cfg["cost"]
    best_key, best = None, None
    for c in candidates(ev.num_units, ev.pb_max, cap_e - theta_e, cap_r - theta_r):
        if not keep(c):
            continue
        pb, pt, nb, cb, nt, ct = c
        assert capacity_ok(nb, cb, nt, ct, theta_e, theta_r, cap_e, cap_r)
        c1 = j1(nb, cb, nt, ct, k["alpha_edge"], k["alpha_regional"])
        c2 = j2(pb, pt, nb, nt, prev, k["cold_start_a"])
        cost = k["w1"] * c1 + k["w2"] * c2
        ez = ev.ezeta(c)
        feasible = ez <= ev.tau_ms
        key = (0, cost, ez, c) if feasible else (1, ez, cost, c)
        if best_key is None or key < best_key:
            best_key = key
            best = {"config": c, "J1": c1, "J2": c2, "cost": cost, "Ezeta_ms": ez,
                    "norm_latency": ez / ev.tau_ms, "feasible": feasible}
    if best is None:
        raise ValueError(f"no candidate for theta=({theta_e}, {theta_r})")
    return best
