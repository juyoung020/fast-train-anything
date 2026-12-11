# N×N 영향계수를 행 블록(batch_size) 단위 batch_function 으로 계산해 중간 텐서 메모리 상한을 둠 (`row-batched-dense-assembly`)

- 분류: `memory-saving`
- 병목: `memory-capacity`
- 사용 저장소: 1개

## 사례

### [LSDOlab/VortexAD](../../analyses/LSDOlab__VortexAD.md)

- 근거: [VortexAD/core/pm/source_doublet/mu_sigma_solver.py · unstructured_AIC_computation_UW_looping_mixed (csdl.experimental.batch_function(compute_aic_batched, batch_size=batch_size, batch_dims=[1]*2+[None]*8))](https://github.com/LSDOlab/VortexAD/blob/f8df3414b06a54c5f3f1bdb7c43333636015d964/VortexAD/core/pm/source_doublet/mu_sigma_solver.py)
- 학습에 쓰는 법: 쌍별 상호작용(N²) 행렬은 행 블록으로 나눠 계산해 GPU/CPU 메모리 피크를 제한한다.
- 함정: 셀 종류 쌍마다 이중 파이썬 루프로 그래프를 기록한다. 셀 종류가 많으면 그래프가 커진다

