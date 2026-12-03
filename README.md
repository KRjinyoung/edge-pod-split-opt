# Edge Pod Configuration & Split Computing — RPi 4B + 노트북

## 소개 및 요약

BigComp 2026 논문 「Dynamic Pod Configuration for FPS-Compliant Split Computing in AI-RAN」의 분할점·pod 구성 공동 최적화 문제를,
라즈베리파이 4B(단말)와 노트북(엣지·리전)에서 측정한 VGG-19 지연으로 다시 풀었습니다.

- 큐 모델: 선행 논문(IEEE TSC 2025)의 queue clearance latency
- 시뮬레이션 코드 작성: Claude 활용
- 단말 4대에서는 단말 연산(PB)이 항상 0이라, 단말을 8대로 늘려 추가로 실험

| 조건 | 결과 |
| --- | --- |
| 단말 4대, τ = 800 ms | Proposed는 10개 epoch 모두 지연 제약 만족 (TSP 6개, SSP 0개). pod 수평 확장 효과 |
| 단말 8대, τ = 1400 ms | PB가 5와 10 사이에서 바뀜. FO보다 cold-start 비용 46% 감소 (30 vs 56) |

## 실험 환경

| 항목 | 내용 |
| --- | --- |
| 단말 | Raspberry Pi 4B (CPU 4스레드), 측정값을 M대에 복제 |
| 엣지·리전 | 노트북 Qualcomm Oryon 10코어 (WSL2)를 나눠 각 5코어 |
| 모델 | VGG-19, 45단위 = Conv·ReLU·MaxPool 37 + AvgPool·Flatten 1 + FC·ReLU·Dropout 7 |
| 무선 | 100 MHz, 0.5 W, 잡음 2×10⁻⁹ W (수식으로 계산) |
| 구성 주기 | 120 s × 10 epoch |

## 측정값

| 항목 | 값 |
| --- | --- |
| RPi 누적 지연 | 1단위 80 ms, 5단위 294 ms, 10단위 544 ms, 15단위 914 ms |
| 노트북 VGG-19 전체 | 1코어 525, 2코어 287, 3코어 207, 4코어 176, 5코어 149 ms |
| 보정계수 | 구간 실행 1.04, 동시 실행 간섭 1.16 |
| 중간 데이터 | 입력 0.6 MB, 1–4단위 후 12.8 MB, 5단위 후 3.2 MB |

## 실험 방법

- epoch마다 엣지·리전의 RAN 예약 코어가 바뀝니다. 엣지는 1 → 5 → 1, 리전은 5 → 1 → 5이고, 논문 Fig. 2에서 역산했습니다.
- 남은 코어로 가능한 모든 (PB, PT, NB, CB, NT, CT)를 시뮬레이션하고, 평균 지연 ≤ τ인 것 중 비용 J1 + J2가 가장 작은 것을 고릅니다.
- 비교 기법: FO(단말 연산 없음), SSP(분할점 1개, pod 1개), TSP(클라우드당 pod 1개)

PB = 0은 단말 연산 없음입니다(논문 표기 PB = 1).

## 결과

### 단말 4대, τ = 800 ms

![단말 4대](results/figures/paper_fig2_M4.png)

- 지연 제약을 만족한 epoch 수: Proposed 10, TSP 6, SSP 0
- 4코어 pod 1개는 213 ms × 4 = 852 ms > 800 ms라 큐가 쌓입니다. 2코어 pod 2개는 347 ms × 2 = 694 ms라 쌓이지 않습니다.
- PB는 항상 0입니다. RPi가 느리고, 앞단 중간 데이터가 입력의 21배이기 때문입니다.

### 단말 8대, τ = 1400 ms

![단말 8대](results/figures/paper_fig2_M8.png)

- PB가 5와 10 사이에서 바뀝니다. Proposed, FO, TSP 모두 10개 epoch에서 지연 제약을 만족합니다.
- FO는 pod를 최대 3개씩 띄워 J2가 56입니다. Proposed는 단말이 연산 일부를 맡아 클라우드당 pod 1개로 처리하고, J2는 30입니다.

## 한계

- 측정값 기반 시뮬레이션이며, 실제 k3s pod와 무선망은 쓰지 않았습니다.
- RAN 예약 코어와 비용 계수는 논문 Fig. 2에서 역산했습니다.
- 간섭계수를 pod가 1개일 때도 적용했습니다. 이를 빼면 단말 4대에서 TSP도 10개 epoch를 모두 만족합니다.

## 실행

```bash
pip install -r requirements.txt
python -m sim.run_epochs --config configs/laptop5.yaml
python -m sim.run_epochs --config configs/laptop5.yaml --num-devices 8 --tau-ms 1400 --out results/epochs_laptop5_M8.csv
python -m sim.plot_paper_fig2 --input results/epochs_laptop5.csv --out results/figures/paper_fig2_M4.png
python -m sim.plot_paper_fig2 --input results/epochs_laptop5_M8.csv --out results/figures/paper_fig2_M8.png
```

측정 스크립트는 `profiling/`, 가정 목록은 [docs/assumptions.md](docs/assumptions.md)에 있습니다.

## 참고 문헌

- D. Jung, H. Ko, D. Kim, M. Bang, S. Pack, "Dynamic Pod Configuration for FPS-Compliant Split Computing in AI-RAN," IEEE BigComp 2026. [DOI](https://doi.org/10.1109/BigComp68355.2026.00035)
- D. Jung et al., "Split Computing for Mobile Devices: Energy and Latency Perspective," IEEE TSC, vol. 18, no. 3, 2025.
