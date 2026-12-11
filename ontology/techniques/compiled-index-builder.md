# 문서→샘플 인덱스(build_sample_idx)와 데이터셋 혼합 인덱스를 pybind C++로 생성, 결과를 .npy로 캐시 (`compiled-index-builder`)

- 분류: `preprocessing-reduction`
- 병목: `preprocessing-cost`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [EleutherAI/gpt-neox](../../analyses/EleutherAI__gpt-neox.md)

- 근거: [megatron/data/helpers.cpp · build_sample_idx_int32 / build_blending_indices](https://github.com/EleutherAI/gpt-neox/blob/4b7d32bb7f6b96ce3ff6014b83a174a4448043d4/megatron/data/helpers.cpp)
- 학습에 쓰는 법: 수십억 토큰 인덱스 생성처럼 큰 파이썬 루프는 C++ 확장 + 디스크 캐시로.
- 함정: 첫 실행 시 컴파일 필요(compile_helper).

