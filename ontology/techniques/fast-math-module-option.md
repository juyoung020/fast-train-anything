# 모듈 단위 fast_math·max_unroll·mode(release/debug) 옵션 (`fast-math-module-option`)

- 분류: `precision`
- 병목: `instruction-throughput`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- 근거: [warp/_src/context.py · module_options={'fast_math': True}](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/_src/context.py)
- 학습에 쓰는 법: 정확도 허용 범위 안에서 근사 수학 함수로 처리량 확보
- 함정: fast_math 는 정확도·NaN 처리를 바꿈 → 결과 변경형 최적화로 정확도 검증 필요

