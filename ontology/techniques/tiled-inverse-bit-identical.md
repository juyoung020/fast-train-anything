# 캐시 친화적인 패널(tiled) 역행렬이 원래 내적과 열 의존 순서를 유지해 비트 동일한 결과를 낸다 (`tiled-inverse-bit-identical`)

- 분류: `cache-blocking`
- 병목: `cache-miss`
- 사용 저장소: 1개

## 사례

### [dietmarwo/SQP-craft](../../analyses/dietmarwo__SQP-craft.md)

- 근거: [crates/activeset/src/dense.rs · inverse_panels / tiled_inverse_preserves_each_column_at_partial_panel_boundaries](https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/crates/activeset/src/dense.rs)
- 학습에 쓰는 법: 블로킹으로 캐시 효율을 높이면서도 연산 순서를 지켜 기존 결과와 비트 대조할 수 있게 한다.

