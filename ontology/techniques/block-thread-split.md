# 패널을 블록으로 나눠 블록당 std::thread, join 후 부분합 (`block-thread-split`)

- 분류: `cpu-parallel`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [techwinder/flow5](../../analyses/techwinder__flow5.md)

- 근거: [flow5-lib/analysis3d/panelanalysis.cpp · makeUnitRHSVectors / makeRHS / makeWakeContribution / makeRHSVWVelocities (hardware_concurrency 분할)](https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/panelanalysis.cpp), [flow5-lib/analysis3d/p3analysis.cpp · P3Analysis::getVelocityVector (블록별 VBlock 후 합)](https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/p3analysis.cpp)
- 학습에 쓰는 법: 부분합을 블록별 버퍼에 쓰고 마지막에 합치면 잠금 없이 병렬 누적.
- 함정: 호출마다 스레드를 새로 만들고 join — 작은 작업엔 생성 비용이 이득을 잡아먹음(스레드 풀 아님)
- 함정: BLAS 스레드 수(openblas_set_num_threads/mkl_set_num_threads)를 따로 맞춤 — 중첩 과다 구독 주의

