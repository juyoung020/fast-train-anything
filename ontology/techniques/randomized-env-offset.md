# 실행마다 0~4096바이트 무작위 환경변수를 넣어 스택 정렬·메모리 배치 편향을 평균화 (`randomized-env-offset`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [sharkdp/hyperfine](../../analyses/sharkdp__hyperfine.md)

- 근거: [src/util/randomized_environment_offset.rs · value](https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/util/randomized_environment_offset.rs)
- 학습에 쓰는 법: CPU 마이크로 최적화(몇 % 개선)는 배치 무작위화 여러 번 평균으로만 인정
- 함정: 환경 크기·링크 순서만 바꿔도 수 % 차이가 날 수 있어 단일 배치 비교는 착시

```
/// [1] Mytkowicz, 2009. Producing Wrong Data Without Doing Anything Obviously Wrong!
pub fn value() -> String { "X".repeat(rand::random_range(0..4096)) }
```

