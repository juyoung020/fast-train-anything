# JustVugg/colibri

## 개요
거대 MoE LLM 을 일반 PC 에서 돌리는 C 추론 엔진(별 5.6만). 전문가 가중치를 라우팅 열기로 VRAM/RAM/NVMe 에 배치("가중치 JIT"). 학습 엔진은 아니지만 **계층 메모리 배치·비동기 읽기·측정 규율**이 학습 데이터 파이프라인과 속도 실험 방법론에 그대로 쓰인다.

## 속도 주장
| 주장 | 조건 |
|---|---|
| GLM-5.2 744B 9.0–9.2 tok/s | 6x RTX 5090, 전체 상주, 선택적 NUMA 인터리브 |
| NVMe 2개 미러 +37.5% | 독립 컨트롤러 |
| MTP 추측: 99.7–104.5 → 115.8–120.1 tok/s | Qwen3.6, CUDA, 같은 출력 |
| MLA KV 57배 작음 | 모델 구조 |

## 기법
1. **열기 기반 3계층 상주** (`c/cu_tier.h` `cut_plan/cut_put/cut_score`, `.coli_usage`): 층별 LRU + 대화에서 배운 고정 핫셋.
2. **비동기 읽기 겹치기**: 전문가 세 행렬을 `pread` 1회, 로더 풀, 배치당 1회 읽기, 라우터 lookahead.
3. **디스크 미러**, **NUMA 인터리브**(전속 6.16 vs 인터리브 8.9 tok/s).
4. **스케줄링 손잡이만 자동 튜닝** (`c/autotune.py` `TUNABLE_KEYS`): 품질 영향 손잡이 제외, 결정론적 재생 비교.
5. **손익 게이트 추측 실행**.

## 검증·측정 (가장 값진 부분)
- `docs/benchmarking.md`: 같은 디스크 대역폭이 방법에 따라 75~3683 MB/s 로 나온 "경고 표", 5규칙, 최소 보고서, 한 번에 변수 하나, 교차 측정, 철회도 공개.
- `docs/experiments/glm52-decode-failure-ledger-2026-07-31.md`: 기각 방향마다 통제 증거·실패 원인·재개 조건. 예) 프로세스 간 +7.1% 가 같은 프로세스 ABBA 에선 -18.8%.
- tiny 픽스처 참조 대조 CI.

## 반면교사
- 격리 커널 승리 ≠ 종단간 승리(실행·동기화·전송이 지배).
- 호스트 매핑 zero-copy 미세 읽기 2.8 GB/s vs 대량 DMA 56 GB/s.
- 계산 균형 추정 배치 -46.2%.

## 출처
- https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/README.md
- https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/docs/benchmarking.md
- https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/docs/experiments/glm52-decode-failure-ledger-2026-07-31.md
- https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/autotune.py
- https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/cu_tier.h
