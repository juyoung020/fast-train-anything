# 타일 단위 wait/consume_token/notify 를 컴파일러 원시연산으로(통신 의존을 데이터 의존으로 표현) (`tile-centric-comm-primitives`)

- 분류: `communication-overlap`
- 병목: `communication`, `developer-time`
- 사용 저장소: 1개

## 사례

### [ByteDance-Seed/Triton-distributed](../../analyses/ByteDance-Seed__Triton-distributed.md)

- 근거: [docs/primitives.md · wait / consume_token / notify / symm_at](https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/docs/primitives.md), [python/triton_dist/kernels/nvidia/allgather_gemm.py · kernel_consumer_gemm_persistent](https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/python/triton_dist/kernels/nvidia/allgather_gemm.py)
- 학습에 쓰는 법: Triton 으로 쓴 GEMM 에 몇 줄만 추가해 all-gather 도착 신호를 타일별로 기다리는 겹치기 커널을 만든다.
- 함정: consume_token 으로 적재 포인터에 토큰을 묶어야 컴파일러가 wait 보다 load 를 앞당기지 않는다
- 함정: 타일이 걸치는 랭크 범위(rank_beg..rank_end) 플래그를 모두 기다려야 함

```
token = dl.wait(ready_ptr + rank_beg, rank_end - rank_beg + 1,
                "gpu", "acquire", waitValue=ready_value)
a_desc = dl.consume_token(a_desc, token)
...
accumulator = tl.dot(a, b.T, accumulator)
```

