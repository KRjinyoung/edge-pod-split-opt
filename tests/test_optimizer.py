import itertools

import numpy as np
import pytest

from sim.cost import capacity_ok, j1, j2
from sim.optimizer import Evaluator, candidates, optimize
from sim.profiles import Profiles
from sim.queue_sim import check_config
from sim.schemes import SCHEMES

CFG = {"capacity": {"edge_max_cores": 3, "regional_max_cores": 3},
       "cost": {"alpha_edge": 1.2, "alpha_regional": 1.0, "cold_start_a": 2.0, "w1": 1.0, "w2": 1.0}}
NU, PBMAX = 4, 2


# ---------- costs: hand-computed ----------

def test_j1():
    assert j1(2, 1, 1, 3, 1.2, 1.0) == pytest.approx(1.2 * 2 + 3)


@pytest.mark.parametrize("cur,prev,want", [
    ((1, 3, 2, 1), None, 2 * 3),                 # first epoch: all pods new
    ((1, 3, 2, 1), (1, 4, 2, 1), 2 * 3),         # PT changed -> all pods
    ((1, 3, 2, 3), (0, 3, 1, 1), 2 * (2 + 2)),   # only PB changed -> all body + new tail
    ((1, 3, 2, 1), (0, 3, 1, 5), 2 * 2),         # only PB changed, fewer tail pods
    ((1, 3, 3, 1), (1, 3, 1, 2), 2 * 2),         # nothing changed -> added body pods only
    ((1, 3, 1, 1), (1, 3, 1, 1), 0),
])
def test_j2(cur, prev, want):
    assert j2(*cur, prev, 2.0) == want


def test_capacity():
    assert capacity_ok(2, 1, 1, 2, 1, 1, 3, 3)
    assert not capacity_ok(2, 1, 1, 3, 1, 1, 3, 3)


# ---------- optimizer vs brute force ----------

@pytest.fixture(scope="module")
def ev(tmp_path_factory):
    d = tmp_path_factory.mktemp("prof")
    (d / "dev.csv").write_text("unit,median_ms\n1,40\n2,40\n")
    # server unit u at c cores: 60/c ms (units 1-4)
    rows = "\n".join(f"{u},{c},{60 / c}" for c in (1, 2, 3) for u in range(1, 5))
    (d / "srv.csv").write_text("unit,cores,median_ms\n" + rows + "\n")
    (d / "sizes.csv").write_text("p,bytes_fp32\n0,100000\n1,20000\n2,5000\n3,1000\n4,100\n")
    prof = Profiles(d / "dev.csv", d / "srv.csv", d / "sizes.csv")
    return Evaluator(prof, 3, 200.0, 4000.0, np.array([20e6, 10e6, 5e6]), NU, PBMAX)


def brute(ev, te, tr, prev, keep):
    """Independent enumeration over the full integer box, then the same selection rule."""
    rows = []
    for c in itertools.product(range(PBMAX + 1), range(NU + 1), *[range(4)] * 4):
        try:
            check_config(*c, NU, PBMAX)
        except ValueError:
            continue
        pb, pt, nb, cb, nt, ct = c
        if not capacity_ok(nb, cb, nt, ct, te, tr, 3, 3) or not keep(c):
            continue
        cost = 1.2 * cb * nb + ct * nt + j2(pb, pt, nb, nt, prev, 2.0)
        ez = ev.ezeta(c)
        rows.append(((0, cost, ez, c) if ez <= ev.tau_ms else (1, ez, cost, c)))
    return min(rows)[3]


def test_candidates_are_valid_and_complete():
    got = set(candidates(NU, PBMAX, 2, 1))
    for c in got:
        check_config(*c, NU, PBMAX)
        assert c[2] * c[3] <= 2 and c[4] * c[5] <= 1
    # (pb, pt) = (0, 2): body options (1,1),(1,2),(2,1); tail (1,1) -> 3 configs
    assert sum(1 for c in got if c[:2] == (0, 2)) == 3


@pytest.mark.parametrize("scheme", list(SCHEMES))
@pytest.mark.parametrize("theta,prev", [((0, 0), None), ((1, 2), (0, 2, 1, 1)), ((2, 0), (1, 3, 1, 2)),
                                        ((0, 3), None)])
def test_optimizer_matches_brute_force(ev, scheme, theta, prev):
    keep = SCHEMES[scheme]
    got = optimize(ev, *theta, prev, keep, CFG)
    assert got["config"] == brute(ev, *theta, prev, keep)
    assert keep(got["config"])


def test_scheme_constraints(ev):
    for name, keep in SCHEMES.items():
        c = optimize(ev, 0, 0, None, keep, CFG)["config"]
        if name == "fo":
            assert c[0] == 0
        if name == "ssp":
            assert c[2] + c[4] == 1 and (c[1] == c[0] or c[1] == NU)
        if name == "tsp":
            assert c[2] <= 1 and c[4] <= 1


def test_infeasible_falls_back_to_min_latency(ev):
    tight = Evaluator(ev.args[4], 3, 1.0, 4000.0, ev.args[3], NU, PBMAX)  # tau = 1 ms: nothing feasible
    got = optimize(tight, 0, 0, None, SCHEMES["proposed"], CFG)
    assert not got["feasible"]
    assert got["Ezeta_ms"] == min(tight.ezeta(c) for c in candidates(NU, PBMAX, 3, 3))
