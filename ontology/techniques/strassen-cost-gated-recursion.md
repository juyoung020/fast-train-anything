# 메모리 읽기·쓰기 비용 모델로 이득일 때만 Strassen 한 단계 재귀 (`strassen-cost-gated-recursion`)

- 분류: `algo-selection`
- 병목: `compute-bound`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [alibaba/MNN](../../analyses/alibaba__MNN.md)

- 근거: [source/backend/cpu/compute/StrassenMatmulComputor.cpp · StrassenMatrixComputor::_generateMatMul](https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/source/backend/cpu/compute/StrassenMatmulComputor.cpp)
- 학습에 쓰는 법: 큰 행렬곱만 Strassen 이득이 있음 — 비용 모델로 크기별 분기
- 함정: penalty는 코어별 상수(FIXME 주석) — 장비마다 손 보정 필요
- 함정: 차원이 pack 단위 2배수가 아니면 재귀 불가, maxDepth로 깊이 제한

```
float AComputeCost = 4 * ((float)eSub * lSub);
float BComputeCost = 4 * (float)lSub * bHSub * hP;
float CComputeCost = 7 * (float)eSub * hSub;
float saveCost = saveMatMulCost - (AComputeCost + BComputeCost + CComputeCost) * penalty;
if (saveCost <= 0.0f) return _generateBasicMatMul(...);
```

