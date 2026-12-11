# 저장 주기(save_freq)·저장 시점(save_pts)만 기록, 적분 dt 와 분리 (`decimated-output-io`)

- 분류: `postprocessing-reduction`
- 병목: `memory-capacity`, `postprocessing-cost`
- 사용 저장소: 2개

다른 이름: VTK 저장은 nsteps_save 마다, 재시작 파일은 nsteps_restart 마다 / 저장 주기(save_freq)·저장 시점(save_pts)만 기록, 적분 dt 와 분리

## 사례

### [byuflowlab/FLOWUnsteady](../../analyses/byuflowlab__FLOWUnsteady.md)

- 근거: [src/FLOWUnsteady_simulation.jl · nsteps_save / nsteps_restart](https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/src/FLOWUnsteady_simulation.jl)
- 학습에 쓰는 법: 시각화·체크포인트 기록 주기를 스텝과 분리

### [nasa/progpy](../../analyses/nasa__progpy.md)

- 근거: [src/progpy/prognostics_model.py · simulate_to_threshold (next_save, save_pts, save_pt_index)](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/prognostics_model.py)
- 학습에 쓰는 법: 궤적 기록은 시뮬 dt 가 아닌 학습에 필요한 주기로만 — 메모리·직렬화 비용 감소.
- 함정: save_pt 과 save_freq 가 겹칠 때 이중 저장 방지 처리(코드 주석).

