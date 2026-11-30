import numpy as np
import pytest

from sim.channel import device_rates, rate_bps, sample_devices
from sim.profiles import Profiles
from sim.queue_sim import check_config, gen_times, simulate, simulate_times

CH = {"bandwidth_hz": 1e8, "tx_power_w": 0.5, "noise_power_w": 2e-9,
      "distance_m": [30, 100], "shadowing_db": 8.0}


# ---------- channel ----------

def test_rate_hand_calc():
    # d = 100 m, X = 0: PL = 128.1 - 37.6 = 90.5 dB, SNR = 0.5 * 10^-9.05 / 2e-9 = 0.22280
    snr = 0.5 * 10 ** -9.05 / 2e-9
    assert rate_bps(100.0, 0.0, CH) == pytest.approx(1e8 * np.log2(1 + snr))
    assert rate_bps(100.0, 0.0, CH) == pytest.approx(29.0e6, rel=0.01)


def test_devices_seeded_and_prefix_stable():
    d3, x3 = sample_devices(3, CH, 42)
    d5, x5 = sample_devices(5, CH, 42)
    assert np.array_equal(d3, d5[:3]) and np.array_equal(x3, x5[:3])
    assert np.all((d5 >= 30) & (d5 <= 100))
    assert np.array_equal(device_rates(4, CH, 7), device_rates(4, CH, 7))
    assert not np.array_equal(device_rates(4, CH, 7), device_rates(4, CH, 8))


# ---------- queues: hand-computable cases ----------

def test_single_device_no_wait():
    # M = 1, total service 10 + 20 + 30 + 40 = 100 < tau = 200: every frame zeta = 100
    r = simulate_times(gen_times(1, 200, 1000), 10, [20], 30, 1, 40, 1)
    assert len(r["zeta"]) == 5
    assert np.allclose(r["zeta"], 100)
    assert np.allclose(r["body_wait"] + r["tail_wait"] + r["head_wait"] + r["tx_wait"], 0)


def test_two_devices_one_body_pod_second_waits():
    # both frames reach the edge at t = 10; second waits one body time (50)
    r = simulate_times(np.zeros((2, 1)), 0, [10, 10], 50, 1, 0, 0)
    assert sorted(r["body_wait"]) == [0, 50]
    assert sorted(r["zeta"]) == [60, 110]


def test_two_devices_two_body_pods_no_wait():
    r = simulate_times(np.zeros((2, 1)), 0, [10, 10], 50, 2, 0, 0)
    assert np.allclose(r["body_wait"], 0)
    assert np.allclose(r["zeta"], 60)


def test_head_queue_builds_when_slower_than_tau():
    # head 150 ms > tau 100 ms: frame f waits f * 50 ms in the device head queue
    r = simulate_times(gen_times(1, 100, 400), 150, [0], 0, 0, 0, 0)
    assert np.allclose(r["head_wait"], [0, 50, 100, 150])
    assert np.allclose(r["zeta"], [150, 200, 250, 300])


def test_jsq_three_jobs_two_pods():
    # arrivals at 0, 0, 0 with S = 30 on 2 pods: starts 0, 0, 30
    r = simulate_times(np.zeros((3, 1)), 0, [0, 0, 0], 30, 2, 0, 0)
    assert sorted(r["body_wait"]) == [0, 0, 30]


def test_jsq_prefers_fewer_jobs_over_index():
    # pod 0 busy until 40 with 1 job, then arrival at 10 must go to idle pod 1
    gen = np.array([[0.0], [10.0]])
    r = simulate_times(gen, 0, [0, 0], 40, 2, 0, 0)
    assert np.allclose(r["body_wait"], 0)


def test_tail_pods_queue_after_body():
    # body 10 on 2 pods (no wait), tail 50 on 1 pod: second frame waits 50 at the tail
    r = simulate_times(np.zeros((2, 1)), 0, [0, 0], 10, 2, 50, 1)
    assert sorted(r["tail_wait"]) == [0, 50]


# ---------- config checks + end-to-end with fake profiles ----------

@pytest.mark.parametrize("cfg", [(0, 45, 1, 1, 0, 0), (3, 3, 0, 0, 1, 2), (0, 20, 2, 1, 1, 3)])
def test_check_config_ok(cfg):
    check_config(*cfg, num_units=45, pb_max=15)


@pytest.mark.parametrize("cfg", [(3, 3, 1, 1, 1, 1), (0, 45, 1, 1, 1, 1), (0, 20, 0, 0, 1, 1),
                                 (16, 20, 1, 1, 1, 1), (5, 4, 1, 1, 1, 1)])
def test_check_config_bad(cfg):
    with pytest.raises(ValueError):
        check_config(*cfg, num_units=45, pb_max=15)


@pytest.fixture
def fake_prof(tmp_path):
    # 4-unit model: mobile units 1-2 take 5 ms each; server unit takes 10/c ms at c cores
    (tmp_path / "dev.csv").write_text("unit,median_ms\n1,5\n2,5\n")
    rows = "\n".join(f"{u},{c},{10 / c}" for c in (1, 2) for u in range(1, 5))
    (tmp_path / "srv.csv").write_text("unit,cores,median_ms\n" + rows + "\n")
    (tmp_path / "sizes.csv").write_text("p,bytes_fp32\n0,1000\n1,500\n2,250\n3,100\n4,10\n")
    return Profiles(tmp_path / "dev.csv", tmp_path / "srv.csv", tmp_path / "sizes.csv",
                    range_factor=1.5, interference_factor=2.0)


def test_profiles_stage_time(fake_prof):
    assert fake_prof.stage_time(0, 2, None, "mobile") == 10
    assert fake_prof.stage_time(1, 3, 2, "server") == pytest.approx(2 * 5 * 3.0)  # x1.5 x2.0
    assert fake_prof.stage_time(2, 2, 1, "server") == 0
    with pytest.raises(ValueError):
        fake_prof.stage_time(0, 3, None, "mobile")


def test_simulate_end_to_end(fake_prof):
    # PB=1, PT=2, NB=1 CB=1, NT=1 CT=2: head 5, tx 500 B * 8 / 4000 bps = 1000 ms?  use 4e6 bps -> 1 ms
    # body unit 2 at 1 core = 10 * 3 = 30, tail units 3-4 at 2 cores = 2 * 5 * 3 = 30
    r = simulate(1, 2, 1, 1, 1, 2, 1, 200, 400, np.array([4e6]), fake_prof, num_units=4, pb_max=2)
    assert np.allclose(r["zeta"], 5 + 1 + 30 + 30)
