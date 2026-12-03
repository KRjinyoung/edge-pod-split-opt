# Edge Pod Configuration & Split Computing — RPi 4B + 노트북 재현

## 1. 소개 및 요약

BigComp 2026 논문 「Dynamic Pod Configuration for FPS-Compliant Split Computing in AI-RAN」의 **분할점·pod 구성 공동 최적화** 문제를,
라즈베리파이 4B(단말)와 노트북(엣지·리전 서버)에서 직접 측정한 VGG-19 레이어별 지연으로 다시 풀어 본 프로젝트입니다.

- 지연 계산에 쓴 큐 모델은 선행 논문(IEEE TSC 2025)의 **queue clearance latency** 모델을 참고했습니다.
- 시뮬레이션 코드 작성에는 Claude(Anthropic)를 활용했습니다.
- 처음에는 단말 4대로 실험했는데, 단말이 연산을 전혀 맡지 않는(PB = 0) 해만 나왔습니다. 그래서 단말을 **8대로 늘려** 분할점이 바뀌는 조건을 추가로 확인했습니다.

**결과 요약**

| 조건 | 결과 |
| --- | --- |
| 단말 4대, 프레임 간격 0.8 s | Proposed는 10개 epoch 모두 지연 제약을 만족. pod를 1개씩만 쓰는 TSP는 6개, SSP는 0개. 이득은 **pod 수평 확장**에서 나옴 |
| 단말 8대, 프레임 간격 1.4 s | 단말이 5–10개 레이어를 맡도록 분할점이 바뀜. 같은 지연 제약을 지키면서 FO보다 pod cold-start 비용이 46% 적음 (30 vs 56) |

## 2. 실험 환경

| 항목 | 논문 | 이 레포 |
| --- | --- | --- |
| 단말 | Jetson Nano 2GB (GPU) × 30 | Raspberry Pi 4B (CPU 4스레드) 측정값을 M대에 복제 |
| 엣지·리전 서버 | Intel i7-10700, 각 28코어 | 노트북 Qualcomm Oryon 10코어 (WSL2)를 나눠 각 5코어 |
| DNN | VGG-19, 입력 224×224×3 | 동일 |
| 프레임워크 | PyTorch | PyTorch 2.14.1 (CPU) |
| 무선 | 100 MHz, 0.5 W, 잡음 2×10⁻⁹ W | 동일 (실제 무선 대신 수식으로 계산) |
| 구성 주기 | 120 s, 10 epoch | 동일 |

**VGG-19 분할 단위 (총 45개)**

VGG-19는 학습 레이어 19개(합성곱 16 + 완전연결 3)지만, 활성화·풀링까지 각각 한 단위로 세어 45개 분할 단위로 나눴습니다.

| 구간 | 구성 | 개수 |
| --- | --- | --- |
| features | Conv 16 + ReLU 16 + MaxPool 5 | 37 |
| 연결부 | AvgPool + Flatten | 1 |
| classifier | FC 3 + ReLU 2 + Dropout 2 | 7 |
| **합계** | | **45** |

분할점 p는 "앞에서 p개 단위를 실행함"을 뜻합니다. PB = 0은 단말이 연산하지 않고 원본을 그대로 보내는 경우로, 논문 표기로는 PB = 1입니다.

## 3. 측정값

지연에 관한 값은 모두 실측이고, 무선 채널과 비용 계수만 가정입니다. 결과 파일은 모두 `data/`에 있습니다.

| 측정 | 방법 | 결과 | 쓰임 |
| --- | --- | --- | --- |
| RPi head 지연 (`rpi.csv`) | 단위 1–15, 4스레드, 워밍업 20 + 100회 중간값 | 누적 1개 80 ms, 5개 294 ms, 10개 544 ms, 15개 914 ms | 단말 처리 시간 |
| 노트북 단위별 지연 (`laptop.csv`) | 45단위 × 코어 1–5, 코어 수마다 새 프로세스를 CPU에 고정 | VGG-19 전체: 1코어 525, 2코어 287, 3코어 207, 4코어 176, 5코어 149 ms | 엣지·리전 처리 시간 |
| 구간 보정계수 (`range_correction.csv`) | 무작위 구간 30개를 통째로 잰 값 ÷ 단위별 합 | 1.04 | 서버 처리 시간에 곱함 |
| 간섭계수 (`interference.csv`) | 같은 구간을 고정된 프로세스 여러 개로 동시에 실행 ÷ 단독 실행 | 1.16 (1코어×4, 2코어×2 평균) | 서버 처리 시간에 곱함 |
| 중간 데이터 크기 (`sizes.csv`, 계산값) | 단위별 출력 텐서 크기 (fp32) | 입력 0.6 MB, 1–4단위 후 12.8 MB, 5단위 후 3.2 MB, 10단위 후 1.6 MB | 무선 전송 시간 |

코어를 4배로 늘려도 약 3배만 빨라집니다(525 → 176 ms). 이 점이 아래 결과의 핵심 원인입니다.

## 4. 실험 방법

### 4.1 시나리오: epoch마다 바뀌는 RAN 예약 코어

각 서버(5코어)에서 RAN 워크로드가 먼저 코어를 가져가고(Θ_E, Θ_R), AI는 서버마다 남은 코어만 씁니다.
엣지와 리전은 따로 정해집니다. 이 값은 논문에 없어서 Fig. 2의 TSP·SSP 코어 사용량에서 역산해 5코어 기준으로 축소했습니다(`data/theta_trace.csv`).

| epoch | 엣지 RAN | 엣지 AI | 리전 RAN | 리전 AI |
| --- | --- | --- | --- | --- |
| 1, 10 | 1 | 4 | 5 | 0 |
| 2, 9 | 2 | 3 | 4 | 1 |
| 3, 8 | 3 | 2 | 3 | 2 |
| 4, 7 | 4 | 1 | 2 | 3 |
| 5, 6 | 5 | 0 | 1 | 4 |

### 4.2 결정 변수

| 변수 | 뜻 |
| --- | --- |
| PB | 첫 번째 분할점. 단말이 앞에서 맡는 단위 수 (0–15) |
| PT | 두 번째 분할점. 엣지가 PB+1..PT를, 리전이 PT+1..45를 맡음 |
| NB, CB | 엣지의 pod 개수, pod당 코어 수 |
| NT, CT | 리전의 pod 개수, pod당 코어 수 |

### 4.3 지연 모델 (선행 논문의 큐 모델)

프레임 하나의 지연은 네 구간의 합이고, 각 구간에는 앞 프레임 때문에 기다리는 큐 청소 지연이 포함됩니다.

```
지연 = head(단말 처리) + 전송(단말→엣지) + body(엣지 pod) + tail(리전 pod)
```

- 단말 M대가 τ마다 동시에 프레임을 생성합니다.
- head와 전송은 단말마다 FIFO 큐 1개입니다.
- body와 tail은 pod 여러 개이고, 대기가 가장 적은 pod로 보냅니다(JSQ).
- 서버 처리 시간 = 단위별 측정값의 합 × 1.04 × 1.16입니다.
- 엣지→리전 전송과 결과 반환은 0으로 둡니다(논문 식에도 없음).
- epoch(120 s)마다 모든 프레임의 평균 지연 E[ζ]를 구하고, E[ζ]/τ ≤ 1이면 제약을 만족한 것으로 봅니다.

선행 논문의 이산 시간 점화식 Q(t+1) = max{Q(t) + 도착한 일 − 1, 0}을 프레임 단위 이벤트 시뮬레이션으로 구현했습니다(`sim/queue_sim.py`).

### 4.4 비용과 목적 함수

```
J1 = 1.2·CB·NB + 1.0·CT·NT        (코어 사용 비용)
J2 = a × (새로 띄우는 pod 수)      (cold-start 비용, a = 2)
목적: min J1 + J2,  제약: 코어 용량, E[ζ] ≤ τ
```

J2의 경우는 논문 식 (2)를 따릅니다. PT가 바뀌면 모든 pod, PB만 바뀌면 body pod 전부와 늘어난 tail pod, 둘 다 그대로면 늘어난 pod만 새로 띄웁니다.
a = 2와 α = 1.2, 1.0은 논문 Fig. 2(a), (b)에서 역산한 값입니다.

### 4.5 전수 탐색

epoch마다 가능한 모든 (PB, PT, NB, CB, NT, CT)를 시뮬레이션하고, 지연 제약을 만족하는 후보 중 비용이 가장 낮은 것을 고릅니다. 만족하는 후보가 없으면 지연이 가장 짧은 것을 고릅니다.
후보 수는 epoch당 128–5,352개이고, 시뮬레이션 1회는 약 0.03 ms라 10 epoch 전체가 약 2초에 끝납니다.

| 기법 | 조건 |
| --- | --- |
| Proposed | 제한 없음 |
| FO | 단말 연산 없음 (PB = 0) |
| SSP | 분할점 1개, pod 총 1개 |
| TSP | 분할점 2개, 클라우드당 pod 최대 1개 |

## 5. 결과

### 5.1 단말 4대, τ = 800 ms

![단말 4대 결과](results/figures/paper_fig2_M4.png)

epoch별 구성 (PB, PT, NB, CB, NT, CT)과 정규화 지연. `!`는 지연 제약 위반입니다. epoch 7–10은 4–1과 대칭입니다.

| epoch | Proposed (= FO) | TSP | SSP |
| --- | --- | --- | --- |
| 1 | 0,45,2,2,0,0 · 0.68 | 5,45,1,4,0,0 · 1.10 ! | 5,45,1,4,0,0 · 1.10 ! |
| 2 | 0,28,1,3,1,1 · 0.79 | 동일 · 0.79 | 10,45,1,3,0,0 · 1.32 ! |
| 3 | 0,17,1,2,1,2 · 0.80 | 동일 · 0.80 | 14,14,0,0,1,2 · 7.76 ! |
| 4 | 0,9,1,1,1,3 · 0.81 | 동일 · 0.81 | 10,10,0,0,1,3 · 1.32 ! |
| 5, 6 | 0,0,0,0,2,2 · 0.68 | 5,5,0,0,1,4 · 1.10 ! | 5,5,0,0,1,4 · 1.10 ! |

- Proposed는 10개 epoch 모두 제약을 만족했습니다. TSP는 6개, SSP는 0개입니다.
- **pod를 나누는 것이 이긴 이유 (epoch 1):** 0.8초마다 프레임 4개가 한꺼번에 들어옵니다.
  - 4코어 pod 1개는 213 ms × 4 = 852 ms로 0.8초를 넘어 큐가 계속 쌓이고, 평균 지연이 4.4초가 됩니다.
  - 2코어 pod 2개는 347 ms × 2 = 694 ms라 큐가 쌓이지 않습니다(평균 0.54초).
  - pod를 1개만 쓸 수 있는 TSP·SSP는 일부 레이어(PB = 5)를 RPi로 넘겨 큐를 막지만, RPi 처리 294 ms와 커진 데이터 전송이 더해져 0.88초가 됩니다.
- **PT는 U자로 움직입니다(45 → 0 → 45).** 코어가 많은 서버 쪽에 레이어를 더 보냅니다. 논문 Fig. 2(e)와 같은 경향입니다.
- **PB는 항상 0이라 Proposed와 FO가 같습니다.** RPi가 느리고(레이어 5개에 294 ms), 앞단 중간 데이터가 입력의 21배(12.8 MB)라 단말 연산의 이득이 없습니다.

### 5.2 단말 8대, τ = 1400 ms

서버가 5코어뿐이라 단말을 늘리면 프레임 간격도 늘려야 해가 존재합니다. 측정값은 그대로 쓰고 단말 수와 τ만 바꿨습니다.

![단말 8대 결과](results/figures/paper_fig2_M8.png)

| epoch | Proposed (= TSP) | FO | SSP |
| --- | --- | --- | --- |
| 1 | 10,45,1,4,0,0 · 0.93 | 0,45,2,2,0,0 · 0.63 | 10,45,1,4,0,0 · 0.93 |
| 2 | 5,26,1,3,1,1 · 0.89 | 0,25,3,1,1,1 · 0.87 | 11,45,1,3,0,0 · 1.06 ! |
| 3 | 5,20,1,2,1,2 · 0.88 | 0,16,1,2,2,1 · 0.78 | 15,15,0,0,1,2 · 4.78 ! |
| 4 | 5,14,1,1,1,3 · 0.88 | 0,7,1,1,3,1 · 0.87 | 11,11,0,0,1,3 · 1.06 ! |
| 5, 6 | 10,10,0,0,1,4 · 0.93 | 0,0,0,0,2,2 · 0.63 | 11,11,0,0,1,4 · 0.99 |

- **PB가 5와 10 사이를 오갑니다.** 논문 Fig. 2(d)처럼 분할점이 RAN 부하에 따라 바뀝니다.
- **Proposed, FO, TSP 모두 10개 epoch에서 제약을 만족했습니다.** SSP는 4개입니다.
- **차이는 비용입니다.** FO는 프레임 8개를 감당하려고 pod를 최대 3개씩 띄워서 J2 합이 56입니다. Proposed는 RPi에 5–10개 레이어를 맡겨 서버 일을 줄이고, 클라우드당 pod 1개로 버텨 J2 합이 30입니다(46% 감소). FO가 pod를 많이 써서 J2가 가장 큰 모습은 논문 Fig. 2(b)와 같습니다.
- FO의 평균 지연이 오히려 짧습니다(0.76 vs 0.90). Proposed는 제약 안에서 비용을 줄이는 쪽을 고른 것입니다.

### 5.3 4대 vs 8대

| | 단말 4대 | 단말 8대 |
| --- | --- | --- |
| Proposed가 앞선 상대 | TSP, SSP | FO, SSP |
| 앞선 방식 | 지연 제약 만족 (10 vs 6) | 같은 제약에서 cold-start 비용 절감 (30 vs 56) |
| 원인 | pod 수평 확장 | 분할점 조절 (단말이 연산 일부 분담) |
| Proposed와 같은 해 | FO | TSP |

두 조건을 합치면 논문의 주장대로 **분할점과 pod 구성을 함께 정해야** 상황마다 이득을 얻을 수 있음을 확인할 수 있습니다.

### 5.4 단말 수·τ sweep과 민감도

- 단말 1–10대 × τ 100–1600 ms 전체 결과: [results/sweep_laptop5.csv](results/sweep_laptop5.csv)
- Proposed가 TSP보다 많은 epoch를 만족하는 것은 서버 용량 한계 근처의 좁은 범위입니다(예: 4대 700–800 ms, 6대 1000–1100 ms). 여유가 있으면 둘 다 만족하고, 더 빡빡하면 둘 다 실패합니다.
- τ ≤ 300 ms는 단말 1대여도 해가 없습니다. 입력 전송 약 45 ms + 노트북 4코어로 VGG-19 전체 213 ms만으로 τ를 넘습니다.
- 민감도 (단말 4대 기준, [results/sensitivity_laptop5.csv](results/sensitivity_laptop5.csv)):

| 변경 | Proposed | TSP | SSP |
| --- | --- | --- | --- |
| 기본 | 10/10 | 6/10 | 0/10 |
| 간섭계수 없음 (1.0) | 10/10 | 10/10 | 4/10 |
| 간섭계수 1.24 | 10/10 | 6/10 | 0/10 |
| shadowing 8 dB | 10/10 | 6/10 | 0/10 |
| 프로파일 p95 | 6/6 | 2/6 | 0/6 |
| 단말 무작위 위상 | 10/10 | 6/10 | 0/10 |
| 거리 30–200 m | 0/10 | 0/10 | 0/10 |

## 6. 논문과 비교 및 한계

**논문과 같은 경향**
- Proposed만 모든 epoch에서 지연 제약을 만족합니다.
- PT가 RAN 부하를 따라 U자로 움직입니다.
- SSP는 J1이 가장 낮지만 지연이 가장 큽니다.
- 단말 8대에서 PB가 바뀌고, FO의 cold-start 비용이 가장 큽니다.

**다른 점**
- 규모: 서버 28코어 → 5코어, 단말 30대 → 4·8대입니다. 그래서 τ가 0.8–1.4초로 깁니다.
- 단말 4대에서는 PB가 항상 0입니다. Jetson GPU보다 RPi CPU가 훨씬 느리기 때문입니다.

**한계**
- 실제 k3s pod나 무선망이 아니라, 측정값 기반 시뮬레이션입니다. cold-start 시간도 실측하지 않았습니다.
- 간섭계수를 pod가 1개일 때도 곱했습니다(보수적 가정). 이를 빼면 단말 4대에서 TSP도 10/10을 만족합니다.
- Θ 트레이스, a, α, 정규화 지연 정의는 논문에 없어 Fig. 2에서 역산했습니다.
- epoch마다 큐를 비우고 시작하며, 직전 구성만 보고 epoch별로 차례로 최적화합니다.
- 제약은 평균 지연 기준이라 개별 프레임은 τ를 넘을 수 있습니다.

전체 가정 목록: [docs/assumptions.md](docs/assumptions.md)

## 7. 재현 방법

```bash
pip install -r requirements.txt   # torch 2.14.1+cpu, torchvision 0.29.2+cpu (RPi도 같은 버전)
pytest -q

# 1) 측정 (결과는 data/에 이미 있음)
python -m common.split_vgg --config configs/laptop5.yaml           # data/sizes.csv
RPI_HOST=pi@<ip> scripts/rpi_profile.sh configs/laptop5.yaml       # data/rpi.csv
python -m profiling.profile_laptop --config configs/laptop5.yaml   # data/laptop.csv
python -m profiling.profile_ranges --config configs/laptop5.yaml   # data/range_correction.csv
python -m profiling.interference --config configs/laptop5.yaml     # data/interference.csv

# 2) 시뮬레이션: 단말 4대
python -m sim.run_epochs --config configs/laptop5.yaml
python -m sim.plot_paper_fig2 --input results/epochs_laptop5.csv --out results/figures/paper_fig2_M4.png

# 3) 시뮬레이션: 단말 8대
python -m sim.run_epochs --config configs/laptop5.yaml --num-devices 8 --tau-ms 1400 --out results/epochs_laptop5_M8.csv
python -m sim.plot_paper_fig2 --input results/epochs_laptop5_M8.csv --out results/figures/paper_fig2_M8.png

# 4) sweep, 민감도
python -m sim.sweep --config configs/laptop5.yaml
python -m sim.sweep --config configs/laptop5.yaml --sensitivity
```

노트북 측정은 WSL2에서, 전원 연결 + Windows 전원 모드 "최고 성능"으로 했습니다. 같은 config면 시뮬레이션 결과는 항상 같습니다(seed 고정).

## 8. 코드 구조

| 경로 | 내용 |
| --- | --- |
| `common/` | VGG-19를 45단위로 펼치기, 구간 서브모델, config 로더 |
| `profiling/` | RPi·노트북 단위별 지연, 구간 보정계수, 동시 실행 간섭 측정 |
| `sim/` | 무선 전송률, 큐 시뮬레이터(numba), 비용 J1·J2, 전수 탐색, 비교 기법, sweep, 그림 |
| `tests/` | 손계산 케이스와 전수 탐색 대조 테스트 |
| `configs/laptop5.yaml` | 모든 상수 (seed 포함) |
| `data/` | 측정 결과 CSV + 측정 환경 메타데이터 |
| `results/` | 시뮬레이션 결과 CSV와 그림 |
| `docs/` | 논문 요약, 가정 목록 |

## 참고 문헌

- D. Jung, H. Ko, D. Kim, M. Bang, S. Pack, "Dynamic Pod Configuration for FPS-Compliant Split Computing in AI-RAN," in *Proc. IEEE BigComp 2026*, pp. 171–174. DOI: [10.1109/BigComp68355.2026.00035](https://doi.org/10.1109/BigComp68355.2026.00035)
- D. Jung et al., "Split Computing for Mobile Devices: Energy and Latency Perspective," *IEEE Transactions on Services Computing*, vol. 18, no. 3, pp. 1798–1810, 2025.

## 라이선스

코드는 [MIT License](LICENSE). 논문 PDF는 저작권 때문에 포함하지 않았습니다.
