# 설계 파일에 기능별 결과·상태를 저장해 열 때 타임라인 재평가를 건너뜀, 공유 바디는 한 번만 저장, 크면 상태를 솎음 (`persisted-per-stage-state-cache`)

- 분류: `postprocessing-reduction`
- 병목: `memory-capacity`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [tangency-labs/solidcraft](../../analyses/tangency-labs__solidcraft.md)

- 근거: [crates/doc/src/model_cache.rs · SavedModel / SavedModel::thinned](https://github.com/tangency-labs/solidcraft/blob/b019c2ef179c69ed240353e31017f489f26e9f9c/crates/doc/src/model_cache.rs)
- 학습에 쓰는 법: 긴 전처리 파이프라인(데이터셋 생성·특징 추출)은 단계별 결과를 내용 공유와 함께 저장해 다시 시작할 때 재계산을 건너뛴다.
- 함정: 솎아낸 상태는 열 때 다시 평가

