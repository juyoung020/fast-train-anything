# 항목 배열을 한 번 Rust 로 넘겨 보관하는 FnBatch 클래스 생성, run/rank 가 rayon par_iter 로 모든 코어에서 실행 (`hot-loop-batch-class`)

- 분류: `cpu-parallel`
- 병목: `launch-overhead`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [erkamyaman/rust-anything](../../analyses/erkamyaman__rust-anything.md)

- 근거: [src/codegen_batch.rs · par_iter 생성](https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/codegen_batch.rs)
- 효과: claim: Fuse.js 50,000 문자열 32배(전 코어), 5.3배(1 코어); source: README.md; conditions: 배치 클래스
- 학습에 쓰는 법: 파이썬에서 개체마다 부르던 함수를 배치 한 번 호출로 바꿔 경계 횡단을 없앤다(GPU 에선 vmap/커널 1회와 같은 원리)
- 함정: 호출자가 배치를 쿼리마다가 아니라 한 번만 만들어야 함
- 함정: JS 에서 Array.from(order, fn) 은 단순 루프의 20배 비용

