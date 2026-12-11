# Ulysses 시퀀스 병렬 — q/k/v 를 all-to-all 로 '시퀀스 분할→헤드 분할' 전환 후 로컬 어텐션, 역전파는 scatter/gather 축을 바꾼 같은 all-to-all (`ulysses-a2a-sequence-parallel`)

- 분류: `parallelism-model`
- 병목: `activation-memory`, `communication`
- 사용 저장소: 2개

다른 이름: Ulysses — 시퀀스 축 분할, 어텐션 전후 all-to-all 로 헤드 축으로 바꿔 계산 / Ulysses 시퀀스 병렬 — q/k/v 를 all-to-all 로 '시퀀스 분할→헤드 분할' 전환 후 로컬 어텐션, 역전파는 scatter/gather 축을 바꾼 같은 all-to-all

## 사례

### [modelscope/ms-swift](../../analyses/modelscope__ms-swift.md)

- 근거: [swift/sequence_parallel/ulysses.py · _SeqAllToAll / DistributedAttention.forward](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/sequence_parallel/ulysses.py)
- 학습에 쓰는 법: 긴 컨텍스트 SFT·RL 에서 활성 메모리를 GPU 수로 나누고 통신은 층당 all-to-all 4 회로 묶는다
- 함정: 헤드 수가 SP 크기로 나눠떨어져야 함(아니면 NotImplementedError) — GQA 의 KV 헤드가 적으면 Ulysses 크기 상한이 낮음
- 함정: Ulysses 를 먼저, 남는 배수는 링 어텐션으로(2단 혼합) 해서 헤드 수 한계를 넘김

```
query_layer = _SeqAllToAll.apply(self.sequence_parallel.sp_group, query, self.scatter_idx, self.gather_idx)
...
def backward(ctx, *grad_output):
    return None, _SeqAllToAll.apply(ctx.group, *grad_output, ctx.gather_idx, ctx.scatter_idx), None, None
```

### [ref/microsoft](../../analyses/ref__microsoft.md)

- 근거: [https://arxiv.org/abs/2309.14509 · DeepSpeed-Ulysses](https://github.com/ref/microsoft/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2309.14509)
- 효과: claim: 기존 대비 4배 긴 시퀀스를 2.5배 빠르게; 시퀀스·장치 비례 증가 시 통신량 일정; source: https://arxiv.org/abs/2309.14509; conditions: ''
- 학습에 쓰는 법: 긴 문맥 학습.
- 함정: 병렬도 ≤ 헤드 수

