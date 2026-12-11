# 손실 순방향 커널에서 로짓 버퍼 자리에 기울기를 제자리로 써 두고, 역전파는 grad_output 스칼라 곱만(1.0 이면 생략) (`grad-in-forward-inplace`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `launch-overhead`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [linkedin/Liger-Kernel](../../analyses/linkedin__Liger-Kernel.md)

- 근거: [src/liger_kernel/ops/cross_entropy.py · liger_cross_entropy_kernel (X 를 기울기 저장소로 재사용)](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/cross_entropy.py), [src/liger_kernel/ops/fused_linear_cross_entropy.py · fused_linear_cross_entropy_backward](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/fused_linear_cross_entropy.py)
- 학습에 쓰는 법: 마지막 손실층은 순방향에서 기울기를 바로 계산해 활성화 저장과 역전파 커널을 없앤다
- 함정: 호출자 소유 로짓을 덮어씀 — 기울기가 필요 없을 때는 X 보존 분기(HAS_GRADIENTS)
- 함정: torch.equal 은 호스트 동기화를 일으킴(추정:)

```
# The forward pass reuses X as gradient storage.
# If cross entropy is the last layer, grad_output is 1.0. Skip the mul to save time
if not torch.equal(grad_output, torch.tensor(1.0, device=grad_output.device)):
    element_mul_kernel[(n_rows,)](...)
```

