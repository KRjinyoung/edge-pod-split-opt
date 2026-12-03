# Edge Pod Configuration & Split Computing — RPi 4B + Laptop

## Overview

Reproduction of the joint split-point and pod-configuration problem from the BigComp 2026 paper "Dynamic Pod Configuration for FPS-Compliant Split Computing in AI-RAN", using VGG-19 latencies measured on a Raspberry Pi 4B (device) and a laptop (edge and regional clouds).

- Simulation built with the help of Claude
- With 4 devices the device-side split point (PB) was always 0 → added an 8-device run
- Queue model follows the queue clearance latency model of the prior work (IEEE TSC 2025)

| Setting | Result |
| --- | --- |
| 4 devices, τ = 800 ms | Proposed meets the latency constraint in all 10 epochs (TSP 6, SSP 0). Gain from horizontal pod scaling |
| 8 devices, τ = 1400 ms | PB moves between 5 and 10. 46% lower cold-start cost than FO (30 vs 56) |

## Setup

| Item | Detail |
| --- | --- |
| Device | Raspberry Pi 4B (CPU, 4 threads) |
| Edge / regional | Laptop, Qualcomm Oryon 10 cores (WSL2), split into 5 cores each |
| Model | VGG-19 split into 45 units (each Conv, ReLU, Pool, FC, etc. counted as one): Conv·ReLU·MaxPool 37 + AvgPool·Flatten 1 + FC·ReLU·Dropout 7 |
| Epochs | 10 epochs of 120 s |

## Measurements

**Raspberry Pi 4B: head latency**

| Units on device | 1 | 5 | 10 | 15 |
| --- | --- | --- | --- | --- |
| Cumulative time (ms) | 80 | 294 | 544 | 914 |

**Laptop: latency by core count**

Each of the 45 units measured with 1–5 cores. Table shows the VGG-19 total.

| Cores | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| Time (ms) | 525 | 287 | 207 | 176 | 149 |

**Intermediate data size**

| Point | Input | After units 1–4 | After 5 units | After 10 units |
| --- | --- | --- | --- | --- |
| Size | 0.6 MB | 12.8 MB | 3.2 MB | 1.6 MB |

## Method

- RAN-reserved cores change every epoch: edge 1 → 5 → 1, regional 5 → 1 → 5 (back-calculated from Fig. 2 of the paper)
- Simulate every (PB, PT, NB, CB, NT, CT) that fits the remaining cores (exhaustive search) → pick the lowest cost J1 + J2 with mean latency ≤ τ
- J1 = core usage cost, J2 = pod cold-start cost, normalized latency = mean latency / τ (≤ 1 meets the constraint)
- Baselines: FO (no device computation), SSP (one split point, one pod), TSP (one pod per cloud)
- PB = 0: no device computation (PB = 1 in the paper's notation)

## Results

### 4 devices, τ = 800 ms

![4 devices](results/figures/paper_fig2_M4.png)

- Epochs meeting the latency constraint: Proposed 10, TSP 6, SSP 0
- One 4-core pod: 213 ms × 4 = 852 ms > 800 ms → queue builds up. Two 2-core pods: 347 ms × 2 = 694 ms → stable
- PB always 0: the RPi is slow, and early intermediate data is 21× the input

### 8 devices, τ = 1400 ms

![8 devices](results/figures/paper_fig2_M8.png)

- PB moves between 5 and 10. Proposed, FO and TSP all meet the constraint in 10 epochs
- FO: up to 3 pods per cloud, J2 = 56. Proposed: device takes part of the computation, one pod per cloud, J2 = 30

## Limitations

- Simulation based on measured latencies; no real k3s pods or wireless network
- RAN-reserved cores and cost coefficients back-calculated from Fig. 2 of the paper
- Interference factor (1.16, slowdown when pods share the laptop) applied even to a single pod. Without it, TSP also meets the constraint in all 10 epochs with 4 devices
- Limited server resources: 5 cores each for edge and regional (28 in the paper) and CPU inference, so one VGG-19 pass takes 149–525 ms. Frame interval therefore extended to 0.8–1.4 s

## Possible extensions

- Deploy real pods with k3s → measure cold-start time and inter-pod interference
- Re-measure server latency with a concurrent RAN workload
- Reproduce the paper's scale with GPU devices (e.g. Jetson) and more server cores
- Find when device computation (PB > 0) pays off with intermediate-data compression (e.g. quantization)
- Extend to other DNNs (e.g. ResNet)

## Run

```bash
pip install -r requirements.txt
python -m sim.run_epochs --config configs/laptop5.yaml
python -m sim.run_epochs --config configs/laptop5.yaml --num-devices 8 --tau-ms 1400 --out results/epochs_laptop5_M8.csv
python -m sim.plot_paper_fig2 --input results/epochs_laptop5.csv --out results/figures/paper_fig2_M4.png
python -m sim.plot_paper_fig2 --input results/epochs_laptop5_M8.csv --out results/figures/paper_fig2_M8.png
```

Measurement scripts: `profiling/`, assumptions: `docs/assumptions.md`

## References

- D. Jung, H. Ko, D. Kim, M. Bang, S. Pack, "Dynamic Pod Configuration for FPS-Compliant Split Computing in AI-RAN," IEEE BigComp 2026. [DOI](https://doi.org/10.1109/BigComp68355.2026.00035)
- D. Jung et al., "Split Computing for Mobile Devices: Energy and Latency Perspective," IEEE TSC, vol. 18, no. 3, 2025.
