# layer k 의 기울기 reduce-scatter 를 scan carry 로 넘겨 layer k-1 재계산+VJP 와 겹침(피크 4층) (`deferred-grad-reduce-scatter`)

- 분류: `communication-overlap`
- 병목: `communication`
- 사용 저장소: 1개

## 사례

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/fsdp_prefetch.md · prefetch_fsdp_defer_grad_reduce_scatter](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/fsdp_prefetch.md)
- 학습에 쓰는 법: 역전파 통신 숨김

