# scan 층 루프를 jax.custom_vjp 파이프라인으로 바꿔 정방향은 W(k+1) all-gather ‖ 층 k 계산, 역방향은 W(k-1) all-gather ‖ 층 k 재계산+vjp, 선택적으로 dW(k+1) reduce-scatter 지연 겹침 (`cross-layer-fsdp-prefetch`)

- 분류: `communication-overlap`
- 병목: `communication`, `gpu-idle`, `latency-bound`
- 사용 저장소: 3개

다른 이름: FSDP 다음 층 all-gather 를 현재 층 계산 중에 미리 발행 / scan 을 custom_vjp 파이프라인으로 바꿔 layer k 계산 중 W(k+1) all-gather, unroll=2+optimization_barrier 이중 버퍼, all_gather(to="reduced") / scan 층 루프를 jax.custom_vjp 파이프라인으로 바꿔 정방향은 W(k+1) all-gather ‖ 층 k 계산, 역방향은 W(k-1) all-gather ‖ 층 k 재계산+vjp, 선택적으로 dW(k+1) reduce-scatter 지연 겹침

## 사례

### [AI-Hypercomputer/maxtext](../../analyses/AI-Hypercomputer__maxtext.md)

- 근거: [docs/guides/optimization/fsdp_prefetch.md · prefetch_fsdp_weights / prefetch_fsdp_defer_grad_reduce_scatter](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/optimization/fsdp_prefetch.md), [src/maxtext/layers/fsdp_prefetch.py · FSDP prefetch custom_vjp pipeline](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/src/maxtext/layers/fsdp_prefetch.py)
- 학습에 쓰는 법: 컴파일러 자동 스케줄을 믿지 말고 층 경계에서 다음 층 통신을 명시적으로 미리.
- 함정: 기본 XLA 스케줄은 집합통신을 각 층 while 본문 안에 둬 임계 경로에 노출될 수 있다(문서).

```
Forward:  all-gather W(k+1) ‖ compute layer k
Backward: all-gather W(k−1) ‖ (recompute + vjp of layer k), then reduce-scatter dW(k)
Backward (defer): reduce-scatter dW(k+1) ‖ all-gather W(k−1) ‖ (recompute + vjp of layer k)
```

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/fsdp_prefetch.md · prefetch_fsdp_weights](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/docs/guides/optimization/fsdp_prefetch.md), [https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/src/maxtext/layers/fsdp_prefetch.py · body optimization_barrier, unroll=2](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://github.com/AI-Hypercomputer/maxtext/blob/2fd863b8ff3ddc86b84448529203764a35d080b3/src/maxtext/layers/fsdp_prefetch.py)
- 학습에 쓰는 법: FSDP 노출 통신 제거; 피크 가중치 fwd 2층/bwd 3층

### [verl-project/verl](../../analyses/verl-project__verl.md)

- 근거: [docs/perf/perf_tuning.rst · Forward prefetch in FSDP training backend](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/perf_tuning.rst)
- 학습에 쓰는 법: 파라미터 샤딩 학습에서 all-gather 지연을 계산 뒤로 숨긴다
- 함정: backward prefetch(BACKWARD_POST)는 중첩 모듈에서 잘못 prefetch 할 수 있어 미지원

