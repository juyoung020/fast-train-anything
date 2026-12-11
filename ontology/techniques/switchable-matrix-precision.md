# 조밀 행렬 정밀도 FP64/FP32 전역 전환(sgetrf 로 메모리·시간 절감) (`switchable-matrix-precision`)

- 분류: `precision`
- 병목: `fp64-throughput`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [techwinder/flow5](../../analyses/techwinder__flow5.md)

- 근거: [flow5-lib/analysis3d/panelanalysis.cpp · s_bDoublePrecision / allocateMatrix (m_aijd vs m_aijf) / LUfactorize (dgetrf_ vs sgetrf_)](https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/panelanalysis.cpp)
- 학습에 쓰는 법: 큰 조밀계는 FP32 분해로 메모리를 절반으로; 정확도가 부족하면 mixed-precision-refinement 로 보완.
- 함정: FP32 경로는 우변을 float 로 복사했다가 다시 double 로 — 반복 개선 없이 정확도 손실을 그대로 받음

