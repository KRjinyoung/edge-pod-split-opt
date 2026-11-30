# dpc-split-computing-repro

Reproduction of "Dynamic Pod Configuration for FPS-Compliant Split Computing in AI-RAN" (BigComp 2026) on a Raspberry Pi 4B + laptop setup.

BigComp 2026 「Dynamic Pod Configuration for FPS-Compliant Split Computing in AI-RAN」 논문의 분할점·pod 구성 공동 최적화 문제를
라즈베리파이 4B(단말)와 노트북(엣지·리전) 실측 프로파일로 다시 풀어, 해당 환경의 최적 분할점과 pod 구성을 도출하는 프로젝트입니다.

> 진행 중. 결과와 재현 방법은 작업이 끝나면 채웁니다 (PROMPTS.md 8단계).

## 원 논문

D. Jung, H. Ko, D. Kim, M. Bang, S. Pack, "Dynamic Pod Configuration for FPS-Compliant Split Computing in AI-RAN,"
in Proc. IEEE BigComp 2026, pp. 171–174. DOI: 10.1109/BigComp68355.2026.00035

## 논문 대비 변경점

| 항목 | 논문 | 이 레포 |
| --- | --- | --- |
| 단말 | Jetson Nano 2GB × 30 | Raspberry Pi 4B 실측 프로파일 × M |
| 엣지·리전 | Intel i7-10700, 각 28코어 | 노트북 ARM 10코어, 각 5코어 |
| DNN | VGG-19 | VGG-19 (동일) |
| 방법 | 실측 지연 기반 수치 시뮬레이션 + 전수 탐색 | 동일 |

자세한 가정: [docs/assumptions.md](docs/assumptions.md)
