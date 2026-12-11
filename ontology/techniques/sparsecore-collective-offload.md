# 집합통신을 SparseCore 로 오프로드(v7x), EP 토큰 통신은 SC0·FSDP 는 SC1 에 고정해 큐 분리; v5p/v6e 는 continuation fusion (`sparsecore-collective-offload`)

- 분류: `communication-overlap`
- 병목: `communication`, `lock-contention`
- 사용 저장소: 1개

## 사례

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/benchmark_and_performance.md · Communication overlaps](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/benchmark_and_performance.md), [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/batch_split.md · batch_split_ep_sparse_core_id](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/batch_split.md)
- 학습에 쓰는 법: 통신 전용 엔진에 일을 나눠 TensorCore 비움

