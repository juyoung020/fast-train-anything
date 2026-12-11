# 수정 Z점수(1.4826·MAD 기준 10배) 이상치와 첫 실행이 유난히 느린 경우를 감지해 워밍업·캐시 준비를 권고 (`robust-outlier-warning`)

- 분류: `measurement`
- 병목: `measurement-error`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [sharkdp/hyperfine](../../analyses/sharkdp__hyperfine.md)

- 근거: [src/outlier_detection.rs · OUTLIER_THRESHOLD](https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/outlier_detection.rs), [src/output/warnings.rs · Warnings::InitialRunOutlier](https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/output/warnings.rs)
- 학습에 쓰는 법: 첫 스텝(컴파일·할당)이 튀면 워밍업으로 빼고, 중간 이상치는 시스템 간섭으로 보고 재측정

```
pub const OUTLIER_THRESHOLD: f64 = 1.4826 * 10.0;
```

