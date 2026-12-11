# NVIDIA/physicsnemo-cfd

## 개요
학습된 CFD 대리모델(DoMINO, GeoTransolver 등)의 평가·활용 도구. 솔버 아님. 가치 있는 아이디어는 "ML 예측을 솔버 초기값으로".

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| 하이브리드 초기화가 수렴을 크게 가속 | workflows/hybrid_initialization_example/README.md | 그림만, 수치 없음 |

## 기법
1. **ML+포텐셜 하이브리드 초기화** — `hybrid_initialization_tools/main.py`: k가 자유류의 1.5~3배 구간에서 sin² 램프로 가중.
2. **bf16 autocast 추론** — `evaluation/models/inference_autocast.py`.
3. **지문 지표 캐시** — `evaluation/benchmarks/metrics_cache.py` SHA-256.
4. **케이스 샤딩 평가** — `benchmarks/distributed_utils.py`.

## 검증·측정
- L2·힘·물리 잔차·UQ 지표, CI.

## 반면교사
- 속도 효과를 수치 없이 그림으로만 제시.

## 출처
- https://github.com/NVIDIA/physicsnemo-cfd/blob/06846c9fbc08b8e82551841897b5294f7e5ef82d/physicsnemo/cfd/hybrid_initialization_tools/main.py
- https://github.com/NVIDIA/physicsnemo-cfd/blob/06846c9fbc08b8e82551841897b5294f7e5ef82d/physicsnemo/cfd/evaluation/models/inference_autocast.py
- https://github.com/NVIDIA/physicsnemo-cfd/blob/06846c9fbc08b8e82551841897b5294f7e5ef82d/physicsnemo/cfd/evaluation/benchmarks/metrics_cache.py
