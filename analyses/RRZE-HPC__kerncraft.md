# RRZE-HPC/kerncraft

## 개요
C 루프 커널 + 기계 모델 YAML → Roofline / ECM 예측 + 실측 벤치. in-core는 OSACA/IACA/llvm-mca, 캐시는 레이어 조건·pycachesim.

## 기법
- `ecm-performance-model`: `T = max(T_comp, Σ T_nOL)`(겹치지 않는 L1←L2←L3←MEM 전송 합), 코어 c에서 `c·T_MEM > T_ECM + ...`이면 포화 → 포화 코어 수.
- `roofline-analysis`: 레벨별 연산 강도 × 대역폭.
- `layer-condition-cache-prediction`: 스텐실 재사용 거리로 적중 레벨 해석 예측.
- `staticcheck-model-vs-measurement`: Benchmark 모델로 실측 대조.

## 학습에 쓰는 법
CPU 워커 수는 ECM 포화 코어 수까지만 — 그 이상은 메모리 대역폭 경쟁만 늘린다.

## 출처
- https://github.com/RRZE-HPC/kerncraft/blob/66433e629256bb3d0550a630de77ff23e2257006/kerncraft/models/ecm.py
- https://github.com/RRZE-HPC/kerncraft/blob/66433e629256bb3d0550a630de77ff23e2257006/kerncraft/models/roofline.py
- https://github.com/RRZE-HPC/kerncraft/blob/66433e629256bb3d0550a630de77ff23e2257006/kerncraft/cacheprediction.py
