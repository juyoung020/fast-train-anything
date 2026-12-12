# 계산 정의와 실행 스케줄(tile·vectorize·parallel·compute_at·store_at)을 분리해 같은 알고리즘을 정확도 변화 없이 여러 스케… (`algorithm-schedule-separation`)

- 분류: `codegen`
- 병목: `compute-bound`, `correctness-risk`, `developer-time`
- 사용 저장소: 2개

다른 이름: 계산 정의와 실행 스케줄(tile·vectorize·parallel·compute_at·store_at)을 분리해 같은 알고리즘을 정확도 변화 없이 여러 스케줄로 시험 / 알고리즘(proc)과 스케줄 변환을 분리해 변환 함수를 차례로 적용(repeat, sched_seq)

## 사례

### [exo-lang/exo](../../analyses/exo-lang__exo.md)

- 근거: [src/exo/API_scheduling.py · scheduling primitives](https://github.com/exo-lang/exo/blob/defe17283d15553ca9d6ad70b2e9f4c22ff36ce2/src/exo/API_scheduling.py), [src/exo/stdlib/scheduling.py · repeat / sched_seq](https://github.com/exo-lang/exo/blob/defe17283d15553ca9d6ad70b2e9f4c22ff36ce2/src/exo/stdlib/scheduling.py)
- 학습에 쓰는 법: 마이크로 커널(GEMM 내부 루프)을 손으로 스케줄링해 C 로 뽑음
- 함정: 변환은 사용자가 직접 골라야 함 — 자동 탐색 없음

### [halide/Halide](../../analyses/halide__Halide.md)

- 근거: [src/BoundsInference.cpp · bounds_inference](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/BoundsInference.cpp), [src/autoschedulers/adams2019/AutoSchedule.cpp · optimal_schedule](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/autoschedulers/adams2019/AutoSchedule.cpp)
- 학습에 쓰는 법: 시뮬·전처리 커널을 '수식 한 벌 + 스케줄 여러 벌'로 써서 CPU/GPU·타일 크기를 정답 대조 없이 바꿔 본다
- 함정: 스케줄은 결과를 바꾸지 않지만 부동소수 재결합(vectorize 된 축소 rfactor)은 비트 결과를 바꿀 수 있음

