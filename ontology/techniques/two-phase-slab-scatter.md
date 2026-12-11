# 셀을 z-슬랩으로 묶어 짝수 슬랩 동시 → 홀수 슬랩 동시, 2단계 scatter-add 로 원자 연산·락 없이 병렬(8색 패스 → join 2회) (`two-phase-slab-scatter`)

- 분류: `thread-sync-reduction`
- 병목: `cache-miss`, `load-imbalance`, `lock-contention`
- 사용 저장소: 1개

## 사례

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- 근거: [crates/filasim-core/src/mg.rs · Level::slabs 주석 / Level::build_slabs / Level::apply_k32 (for phase in 0..2, slabs.iter().skip(phase).step_by(2))](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs)
- 학습에 쓰는 법: 입자→격자, 요소→노드 scatter 를 원자 연산 대신 공간 분할 2단계로 처리. 동기화 지점도 8회에서 2회로 줄어든다.
- 함정: 같은 단계 슬랩이 z 로 두 셀 이상 떨어져 있다는 불변식에 unsafe 가 의존한다(UnsafeSlice)
- 함정: 슬랩 경계는 활성 셀 수 기준으로 나눠야 부하가 균형을 이룬다

```
for phase in 0..2 {
    let slabs: Vec<&Vec<u32>> = self.slabs.iter().skip(phase).step_by(2).collect();
    // SAFETY: same-phase slabs are ≥2 cells apart in z.
    par::for_each(&slabs, |slab| {
        for &ci in slab.iter() {
            unsafe { self.apply_cell_both::<COLUMN>(ci as usize, x, &ys) };
```

