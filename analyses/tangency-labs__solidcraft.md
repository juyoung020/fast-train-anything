# tangency-labs/solidcraft

## 개요
Rust 로 만든 파라메트릭 CAD 다. 고속화 관점에서 쓸 만한 것은 캐시 두 가지와 오라클 검증이다.

## 속도 주장
수치로 된 주장은 없다. `lm_memo.rs` 주석에 "repeats were most of the time" 라는 정성적 언급만 있다.

## 기법
- **scoped-bitexact-run-memo** (`crates/sketch/src/lm_memo.rs`)
  - 문제: 편집이 한 번에 풀리지 않으면 연속법으로, 그것도 실패하면 2, 4, 8, 16단계로 나눠 다시 푼다. 매 시도가 같은 상태에서 출발하므로 앞선 하위 실행을 그대로 반복했고, 이 반복이 시간의 대부분을 차지했다.
  - 해결: LM 실행이 읽는 입력 전체를 비트 단위로 해시해 결과를 기억한다.
  - 캐시는 thread_local 이고 최대 512개다. Drop 가드가 범위가 끝나면(패닉 포함) 캐시를 비운다.
- **persisted-per-stage-state-cache** (`crates/doc/src/model_cache.rs`)
  - 기능별 결과를 설계 파일에 저장해 두어, 파일을 열 때 재평가하지 않는다.
  - 공유 바디는 한 번만 저장한다. 공간이 모자라면 일부 상태를 솎아내고(`thinned`), 열 때 그 부분만 다시 평가한다.
- **independent-oracle-tests** (`docs/oracle.md`)
  - 90/90 통과. 기준값은 해석해 69개, FreeCAD 21개다.
  - 비교 항목은 부피, 면적, 무게중심, bbox, Hausdorff 거리다.

## 검증·측정
오라클 대조를 하고, STEP 으로 내보낸 뒤 다시 읽어 확인한다.

## 학습에 쓰는 법
단계를 늘려 재시도하는 루틴(커리큘럼, 연속법)에서 반복되는 하위 계산은 비트 키 메모로 제거한다.

## 출처
- https://github.com/tangency-labs/solidcraft/blob/b019c2ef179c69ed240353e31017f489f26e9f9c/crates/sketch/src/lm_memo.rs
- https://github.com/tangency-labs/solidcraft/blob/b019c2ef179c69ed240353e31017f489f26e9f9c/crates/doc/src/model_cache.rs
- https://github.com/tangency-labs/solidcraft/blob/b019c2ef179c69ed240353e31017f489f26e9f9c/docs/oracle.md
