# 쿼리를 테이블 단위 연속 슬라이스로 받아 컴파일러 자동 벡터화(AVX2) (`contiguous-slice-iteration`)

- 분류: `simd-intrinsics`
- 병목: `instruction-throughput`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [bevyengine/bevy](../../analyses/bevyengine__bevy.md)

- 근거: [benches/benches/bevy_ecs/iteration/iter_simple_contiguous_avx2.rs · Benchmark::run (contiguous_iter_mut, #[target_feature(enable = "avx2")])](https://github.com/bevyengine/bevy/blob/3818d2003a0f3f1ac4b7ed188a60995cbccfcfcc/benches/benches/bevy_ecs/iteration/iter_simple_contiguous_avx2.rs)
- 학습에 쓰는 법: 개체 루프를 엔티티별 반복자 대신 연속 슬라이스 커널로 짜서 SIMD 를 확보한다.
- 함정: 변경 감지 틱 갱신이 있으면 슬라이스 반복 이점이 줄어 no_detection 변형 벤치를 따로 둠

```
#[target_feature(enable = "avx2")]
unsafe fn exec(position: &mut [Position], velocity: &[Velocity]) {
    for i in 0..position.len() { position[i].0 += velocity[i].0; }
}
let iter = self.1.contiguous_iter_mut(&mut self.0).unwrap();
```

