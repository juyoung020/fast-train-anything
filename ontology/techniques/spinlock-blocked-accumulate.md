# 여러 프로그램이 같은 기울기 행에 더할 때 D 구간별 스핀락(n_locks)으로 직렬화, 선택적 Kahan 합 (`spinlock-blocked-accumulate`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`, `numerical-drift`
- 사용 저장소: 1개

## 사례

### [apple-aiml-research/ml-cross-entropy](../../analyses/apple-aiml-research__ml-cross-entropy.md)

- 근거: [cut_cross_entropy/cce_backward.py · _mm_backward (lock_offset, tl_lock_add / tl_lock_kahan_sum)](https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/cce_backward.py), [cut_cross_entropy/tl_utils.py · tl_lock_add](https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/tl_utils.py)
- 학습에 쓰는 법: 원소별 atomic_add 대신 블록 단위 락+일반 load/store 로 bf16 누적과 보상 합을 가능하게 한다
- 함정: 락을 D 구간별로 여러 개 두어 경쟁을 나눔 — 하나만 두면 직렬화
- 함정: bf16 누적은 긴 시퀀스에서 정밀도 손실 → Kahan(보상 합) 또는 fp32 임시 버퍼

```
lock_offset = d // tl.cdiv(D, BLOCK_D * n_locks)
while tl.atomic_cas(lock_ptr, 0, 1) == 1:
    pass
cur_v = tl.load(ptrs, mask=mask, other=0.0, eviction_policy="evict_last")
tl.store(ptrs, v + cur_v, mask=mask, eviction_policy="evict_last")
tl.atomic_xchg(lock_ptr, 0)
```

