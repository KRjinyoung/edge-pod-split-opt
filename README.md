# Edge Pod Configuration & Split Computing — Reproduction on RPi 4B + Laptop

BigComp 2026 「Dynamic Pod Configuration for FPS-Compliant Split Computing in AI-RAN」 논문의 분할점·pod 구성 공동 최적화 문제를
라즈베리파이 4B(단말)와 노트북(엣지·리전)에서 실측한 레이어별 지연으로 다시 풀어, 이 하드웨어에서의 최적 분할점과 pod 구성을 구한 프로젝트입니다.

## 요약

- 단말(RPi 4B)과 서버(노트북 코어 1–5)의 VGG-19 레이어별 지연을 직접 측정하고, 이를 이벤트 단위 큐 시뮬레이터에 넣어 epoch마다 (PB, PT, NB, CB, NT, CT)를 전수 탐색했습니다.
- 단말 4대, τ = 800 ms에서 Proposed는 10개 epoch 모두 τ를 지켰고, TSP는 6개, SSP는 0개 epoch에서만 지켰습니다.
- 논문과 달리 이 하드웨어에서는 단말에서 연산하지 않는 것(PB = 0)이 항상 최적이었습니다. RPi CPU가 느리고 앞단 중간 데이터가 입력보다 크기 때문입니다.

## 원 논문

D. Jung, H. Ko, D. Kim, M. Bang, S. Pack, "Dynamic Pod Configuration for FPS-Compliant Split Computing in AI-RAN,"
in Proc. IEEE BigComp 2026, pp. 171–174. DOI: [10.1109/BigComp68355.2026.00035](https://doi.org/10.1109/BigComp68355.2026.00035)

큐 모델은 선행 논문 D. Jung et al., "Split Computing for Mobile Devices: Energy and Latency Perspective," IEEE TSC 18(3), 2025를 따랐습니다.

## 논문 대비 바꾼 점

| 항목 | 논문 | 이 레포 |
| --- | --- | --- |
| 단말 | Jetson Nano 2GB (GPU) × 30 | Raspberry Pi 4B (CPU 4스레드) 실측 프로파일 × M대 |
| 엣지·리전 | Intel i7-10700, 각 28코어 | 노트북 Qualcomm Oryon 10코어 (WSL2), 각 5코어 |
| 코어별 지연 | 미기재 | 코어 1–5 각각 실측 (코어를 프로세스 시작 때부터 고정) |
| 워크로드 | 미기재 (Fig. 2) | M = 4대, τ = 800 ms (1.25 FPS), M·τ sweep으로 선정 |
| DNN | VGG-19 | VGG-19, 45개 유닛으로 분할 (동일) |
| 방법 | 실측 지연 기반 시뮬레이션 + 전수 탐색 | 동일 (이벤트 단위 큐 시뮬레이터, numba) |

## 결과

![Fig. 2 재현](results/figures/fig2_laptop5.png)

epoch별 최적 구성 (PB, PT, NB, CB, NT, CT)과 정규화 지연 L = E[ζ]/τ. `!`는 τ 초과 (실행 가능한 해가 없어 지연 최소 해를 고른 것).

| epoch | Θ_E, Θ_R | Proposed | FO | SSP | TSP |
| --- | --- | --- | --- | --- | --- |
| 1 | 1, 5 | 0,45,2,2,0,0 · 0.68 | 0,45,2,2,0,0 · 0.68 | 5,45,1,4,0,0 · 1.10 ! | 5,45,1,4,0,0 · 1.10 ! |
| 2 | 2, 4 | 0,28,1,3,1,1 · 0.79 | 0,28,1,3,1,1 · 0.79 | 10,45,1,3,0,0 · 1.32 ! | 0,28,1,3,1,1 · 0.79 |
| 3 | 3, 3 | 0,17,1,2,1,2 · 0.80 | 0,17,1,2,1,2 · 0.80 | 14,14,0,0,1,2 · 7.76 ! | 0,17,1,2,1,2 · 0.80 |
| 4 | 4, 2 | 0,9,1,1,1,3 · 0.81 | 0,9,1,1,1,3 · 0.81 | 10,10,0,0,1,3 · 1.32 ! | 0,9,1,1,1,3 · 0.81 |
| 5 | 5, 1 | 0,0,0,0,2,2 · 0.68 | 0,0,0,0,2,2 · 0.68 | 5,5,0,0,1,4 · 1.10 ! | 5,5,0,0,1,4 · 1.10 ! |
| 6 | 5, 1 | 0,0,0,0,2,2 · 0.68 | 0,0,0,0,2,2 · 0.68 | 5,5,0,0,1,4 · 1.10 ! | 5,5,0,0,1,4 · 1.10 ! |
| 7–10 | 4–7 역순 | 4–1과 대칭 | | | |

전체 표: [results/configs_laptop5.csv](results/configs_laptop5.csv), 원시 결과: [results/epochs_laptop5.csv](results/epochs_laptop5.csv)

- Proposed는 10개 epoch 모두 τ를 지킵니다. TSP는 6개, SSP는 0개 epoch에서만 지킵니다.
- 둘 다 τ를 지킨 epoch에서 Proposed와 TSP의 비용은 같습니다.
- Θ에 따라 PT가 45 → 0 → 45로 U자로 움직이고, Proposed는 코어가 남는 쪽에 pod를 2개까지 씁니다 (논문 Fig. 2와 같은 경향).
- **논문과 다른 점:** Proposed가 모든 epoch에서 PB = 0을 골라 FO와 같은 해가 됩니다.
  RPi에서 head를 1유닛만 돌려도 80 ms(PB = 15면 914 ms)가 걸리고, 중간 데이터도 입력(0.6 MB)보다 큰 1.6–12.8 MB라 전부 넘기는 것이 항상 낫습니다.
  논문(Jetson GPU)에서는 PB가 논문 표기 기준 1(단말 연산 없음, 이 레포의 PB = 0)과 11 사이를 오갑니다.
- τ ≤ 300 ms는 단말 1대여도 해가 없습니다. 입력 전송(~45 ms) + 노트북 4코어로 VGG-19 전체(~213 ms, 보정 포함)만으로 프레임 하나가 τ를 넘습니다.
  전체 sweep: [results/sweep_laptop5.csv](results/sweep_laptop5.csv)

민감도 ([results/sensitivity_laptop5.csv](results/sensitivity_laptop5.csv), M = 4, τ = 800 ms):

| 변경 | Proposed τ 만족 | TSP | SSP |
| --- | --- | --- | --- |
| 기본 | 10/10 | 6/10 | 0/10 |
| shadowing 8 dB | 10/10 | 6/10 | 0/10 (L 최대 28) |
| 간섭계수 1.24 | 10/10 | 6/10 | 0/10 |
| 간섭계수 없음 (1.0) | 10/10 | 10/10 | 4/10 |
| 프로파일 p95 | 6/6 (해가 있는 epoch 6개) | 2/6 | 0/6 |
| 단말 무작위 위상 | 10/10 | 6/10 | 0/10 |
| a = 0, 4 / ω2 = 0, 2 | 구성 변화 없음 (비용만 바뀜) | | |
| 거리 30–200 m | 0/10 (해 없음) | 0/10 | 0/10 |

## 재현 방법

```bash
pip install -r requirements.txt   # torch 2.14.1+cpu, torchvision 0.29.2+cpu (RPi도 같은 버전)
pytest -q

# 1) 측정 (결과는 data/에 이미 있음)
python -m common.split_vgg                                    # data/sizes.csv (중간 데이터 크기)
RPI_HOST=pi@<ip> scripts/rpi_profile.sh configs/laptop5.yaml  # RPi head 유닛 1–15 -> data/rpi.csv (SSH 키 인증 필요)
python -m profiling.profile_laptop --config configs/laptop5.yaml   # 45 유닛 x 코어 1–5 -> data/laptop.csv
python -m profiling.profile_ranges --config configs/laptop5.yaml   # 구간 보정계수 -> data/range_correction.csv
python -m profiling.interference --config configs/laptop5.yaml     # 간섭계수 -> data/interference.csv

# 2) 시뮬레이션
python -m sim.run_epochs --config configs/laptop5.yaml         # results/epochs_laptop5.csv
python -m sim.plot_fig2 --input results/epochs_laptop5.csv     # 그림 + results/configs_laptop5.csv
python -m sim.sweep --config configs/laptop5.yaml              # M x tau -> results/sweep_laptop5.csv
python -m sim.sweep --config configs/laptop5.yaml --sensitivity
```

노트북 측정은 WSL2 안에서, 전원 연결 + Windows 전원 모드 "최고 성능"으로 했습니다. 같은 config면 시뮬레이션 결과는 같습니다 (seed 고정).

## 코드 구조

| 경로 | 내용 |
| --- | --- |
| `common/` | VGG-19를 45개 유닛으로 펼치기, 구간 서브모델, config 로더 |
| `profiling/` | RPi·노트북 레이어별 지연, 구간 보정계수, 동시 실행 간섭 측정 |
| `sim/` | 무선 전송률, 큐 시뮬레이터(numba), 비용 J1·J2, 전수 탐색, 비교 기법, sweep, 그림 |
| `tests/` | 손계산 케이스와 전수 탐색 대조 테스트 (pytest 63개) |
| `configs/laptop5.yaml` | 모든 상수 (seed 포함) |
| `data/` | 측정 결과 CSV + 측정 환경 메타데이터 JSON |
| `results/` | 시뮬레이션 결과 CSV와 그림 |
| `docs/` | 논문 요약, 가정 목록 |

## 측정값과 가정

**실측:**
- RPi 4B 유닛 1–15 지연 (4스레드, 워밍업 20 + 100회 median): PB별 누적 80, 88, 271, … , 914 ms
- 노트북 45 유닛 × 코어 1–5 지연: 전체 합 525 / 287 / 207 / 176 / 149 ms, 반복 측정 차이 3% 이내
- 구간 보정계수 1.04: 무작위 구간 30개를 통째로 잰 값 / 레이어 합
- 간섭계수 1.16: pod 여러 개를 동시에 돌릴 때의 지연 증가 (1코어×4, 2코어×2 평균)

**가정 (시뮬레이션):**
- 무선: B = 100 MHz 단말별 전용, p = 0.5 W, 잡음 2×10⁻⁹ W, d ~ U(30, 100) m, 기본 shadowing 0 dB. 실제 Wi-Fi는 쓰지 않았습니다.
- 단말 M대가 τ마다 동시에 프레임 생성, body·tail은 JSQ로 pod 배정, 엣지→리전 전송과 결과 반환 지연은 0
- epoch(120 s)마다 큐를 비우고 시작하며, E[ζ]는 epoch 안 모든 프레임의 평균
- 간섭계수는 pod가 하나뿐일 때도 곱해서 보수적인 쪽입니다.
- 해가 없는 epoch는 E[ζ] 최소 해를 고릅니다 (모든 기법 동일).

**한계:**
- 단말은 RPi 1대 측정값을 M대에 복제했고, 실제 k3s pod나 네트워크로 돌린 것이 아닙니다 (k3s 기반 실측 테스트베드는 향후 과제).
- 5+5코어라 τ를 논문 수준(수십~수백 ms)으로 낮추면 해가 없습니다. 결과는 τ = 800 ms에서의 비교입니다.
- 최적화는 epoch마다 탐욕적으로 풀기 때문에 J2가 이전 구성에 따라 달라집니다. 일부 sweep 지점에서는 비교 기법의 누적 비용이 더 낮기도 합니다.

전체 가정 목록: [docs/assumptions.md](docs/assumptions.md), 논문 요약: [docs/paper_summary.md](docs/paper_summary.md)

## 라이선스

코드는 [MIT License](LICENSE). 원 논문 PDF는 저작권 때문에 포함하지 않았습니다.
