# 실행 계획 (3–4주)

첫 마일스톤: 2주차 말에 epoch별 최적 분할점·pod 구성이 나오는 것.

## Phase 0 · 환경 준비 (1–2일)

- 노트북: WSL2 Ubuntu 24.04 arm64 + PyTorch. `.wslconfig`에 `processors=10`. 전원 연결, Windows 전원 모드 "최고 성능".
- RPi 4B: 64비트 Raspberry Pi OS + aarch64 PyTorch wheel. 방열판·팬, governor performance, 스로틀링 기록.
- 양쪽 PyTorch·torchvision 버전 동일. `common/split_vgg.py` 공유.

## Phase 1 · 측정 (3–4일)

1. RPi: 유닛 1–15, 스레드 4개, 워밍업 20회 + 측정 100회, median·p95
2. 노트북: 45 유닛 × 코어 1–5 (`sched_setaffinity` + `torch.set_num_threads`)
3. 구간 보정: 무작위 구간 30개 직접 측정 → 레이어 합 대비 보정계수
4. 간섭: 코어 0–4와 5–9 동시 실행 vs 단독 → 간섭계수
5. 중간 데이터 크기: shape에서 계산

## Phase 2 · 시뮬레이터 (1주)

1. 이벤트 단위 큐 시뮬레이션 (head/전송 FIFO, body/tail JSQ + pod별 FIFO), numba
2. 지연: RPi·노트북 프로파일, 전송 = 크기/λ
3. J1, J2, 용량 제약(5코어), 지연 제약
4. 전수 탐색: epoch당 최대 약 7.5만 조합 (PB·PT 616 × tier당 (N, C) 11 × 11)
5. Proposed / FO / SSP / TSP
6. 10 epoch × 120 s, J2는 직전 구성 기준

## Phase 3 · 결과 (1주)

- M = 1–10, τ = 100–500 ms sweep → 구성 변화가 의미 있는 기본값 선정
- Fig. 2 형식 9개 패널 + epoch별 최적 구성 표
- 민감도: a, ω2, 거리 범위, 도착 위상, (선택) jetson_equiv 단말 프로파일

## 성공 기준

- [ ] Proposed가 해가 있는 모든 epoch에서 E[ζ] ≤ τ
- [ ] τ를 지키는 비교 기법 대비 Proposed 비용이 낮거나 같음
- [ ] TSP·SSP가 τ를 넘는 epoch가 존재
- [ ] Θ 변화에 따라 PT, NB, NT가 움직임 (Fig. 2 경향 비교)
- [ ] 구간 실측 대비 서브모델 지연 오차가 작음

## 리스크

| 리스크 | 대응 |
| --- | --- |
| RPi head가 매우 느려 PB = 0 고정 | 그 자체가 결론. 비교용 jetson_equiv 선택 |
| 5코어로 부하 감당 불가 | M·τ sweep |
| 동시 실행 간섭 | 간섭계수 반영 |
| 열 스로틀링 | 클럭·온도 기록, 측정 사이 휴지 |
| 레이어 지연 비가산성 | 구간 보정계수 |

## 선택 확장: 실측 테스트베드

본 작업 후에만. WSL2(mirrored 네트워킹, systemd) + k3s(`--cpu-manager-policy=static --reserved-cpus=0-1`),
엣지·리전 각 4코어. gRPC stage 서버(body·tail 공용) + JSQ 라우터, stress-ng로 Θ 재현,
오케스트레이터가 120 s마다 optimizer 호출 후 Deployment patch. RPi는 Wi-Fi(5 GHz, 절전 끔)로 연결,
실측 전송률이 수십~100 Mbps대면 M = 2–4, PB = 0 입력은 uint8. RPi 시계로 잰 E2E 지연을 시뮬레이터와 비교(목표 ±15%).
