# 논문 요약

Jung, Ko, Kim, Bang, Pack, "Dynamic Pod Configuration for FPS-Compliant Split Computing in AI-RAN,"
IEEE BigComp 2026, pp. 171–174. DOI: 10.1109/BigComp68355.2026.00035

선행 논문(큐 모델 출처): Jung et al., "Split Computing for Mobile Devices: Energy and Latency Perspective,"
IEEE Trans. Services Computing, 18(3), 2025.

## 문제

엣지·리전의 RAN 예약량(Θ_E, Θ_R)이 epoch(120 s)마다 바뀔 때, 분할점 2개와 pod 구성을 함께 골라
비용을 줄이면서 평균 추론 지연을 프레임 간격 τ 이하로 유지한다.

- 추론 경로: head(단말) → 단말 전송 큐 → body(엣지, NB개 pod, pod당 CB코어) → tail(리전, NT개 pod, pod당 CT코어)
- 총 지연 ζ = ζ_H + ζ_W + ζ_B + ζ_T, 각 항에 큐 청소 지연 포함
- 큐 청소 지연(선행 논문): Q(t+1) = max{ Q(t) + Σ_f δ(t = t_{m,f}) L_{m,f} − 1, 0 }
- Non-RT RIC가 (PB, PT, NB, CB, NT, CT) 결정, Near-RT RIC가 pod 단위 부하분산

## 수식

```
J1 = α_B·C_B·N_B + α_T·C_T·N_T

J2 = a{ δ(P_T ≠ P_T^prev)(N_B + N_T)
      + δ(P_B ≠ P_B^prev)δ(P_T = P_T^prev)(N_B + max(N_T − N_T^prev, 0))
      + δ(P_B = P_B^prev)δ(P_T = P_T^prev)(max(N_B − N_B^prev, 0) + max(N_T − N_T^prev, 0)) }

min E[ω1·J1 + ω2·J2]
s.t. N_B·C_B + Θ_E ≤ C_E^max,  N_T·C_T + Θ_R ≤ C_R^max,  E[ζ] ≤ τ
```

풀이: 전수 탐색.

## 비교 기법

| 기법 | 제약 |
| --- | --- |
| Proposed | 전체 탐색 |
| FO | 단말 연산 없음 (논문 표기 PB = 1) |
| SSP | 분할점 1개, NB + NT = 1 |
| TSP | 분할점 2개, NB ≤ 1, NT ≤ 1 |

## 논문 실험 설정

| 항목 | 값 |
| --- | --- |
| DNN | VGG-19, 224×224×3, PyTorch로 레이어별 지연 측정 |
| 단말 | Jetson Nano 2GB × 30 |
| 엣지·리전 | Intel i7-10700, 각 28코어(시뮬레이션 용량), 1코어 단위 |
| 무선 | 100 MHz, 0.5 W, 잡음 2×10⁻⁹ W |
| 구성 주기 | 120 s, 10 epoch |

## Fig. 2에서 읽은 경향 (재현 비교 기준)

- 정규화 지연: Proposed ≈ 1 이하 유지, SSP ≈ 14–16, TSP는 epoch에 따라 1–14, FO는 0–9
- J1: Proposed·FO·TSP는 가용 코어를 거의 다 씀. SSP는 일부 epoch에서 가장 낮음
- J2: TSP·SSP(0–4) < Proposed(4–6) < FO(최대 14, PT가 바뀌는 epoch마다 급등)
- PT: 모든 기법이 Θ를 따라 U자 (45 → 최소 → 45)
- PB: Proposed는 1과 11 사이를 오감, SSP는 15 고정, FO는 1 고정
- NB, NT: FO가 가장 많은 pod(최대 5)를 씀. TSP·SSP는 0 또는 1
