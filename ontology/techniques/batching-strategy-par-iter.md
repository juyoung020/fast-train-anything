# par_iter 배치 크기를 항목수/스레드수로 자동, 상·하한과 스레드당 배치 수 조절 (`batching-strategy-par-iter`)

- 분류: `scheduling-batching`
- 병목: `launch-overhead`, `load-imbalance`
- 사용 저장소: 1개

## 사례

### [bevyengine/bevy](../../analyses/bevyengine__bevy.md)

- 근거: [crates/bevy_ecs/src/batching.rs · BatchingStrategy](https://github.com/bevyengine/bevy/blob/3818d2003a0f3f1ac4b7ed188a60995cbccfcfcc/crates/bevy_ecs/src/batching.rs)
- 학습에 쓰는 법: CPU 병렬 개체 업데이트에서 작업 단위 크기를 스케줄 오버헤드와 부하 균형 사이로 맞춘다.
- 함정: 항목별 작업량이 균일하다는 가정 - 불균일하면 batches_per_thread 를 늘려 부하 분산

```
/// By default, this batch size is automatically determined by dividing the
/// number of items to process by the number of threads (rounded up).
pub batches_per_thread: usize,
```

