# 옵티마이저 상태를 cudaMallocManaged 통합 메모리에 두고 필요 시 prefetch (`paged-optimizer-unified-memory`)

- 분류: `memory-saving`
- 병목: `memory-capacity`, `pcie-transfer`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [bitsandbytes-foundation/bitsandbytes](../../analyses/bitsandbytes-foundation__bitsandbytes.md)

- 근거: [bitsandbytes/functional.py · get_paged](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/functional.py), [bitsandbytes/functional.py · GlobalPageManager.prefetch_all](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/functional.py)
- 학습에 쓰는 법: 긴 시퀀스 배치에서 가끔 나는 OOM 스파이크를 옵티마이저 상태 축출로 흡수
- 함정: 메모리 스파이크 때만 CPU 로 밀려나고 평소엔 GPU 에 있음 — 상시 부족하면 PCIe 왕복으로 매우 느려짐

```
managed_ptr = lib.cget_managed_ptr(ct.c_size_t(num_bytes))
out = torch.frombuffer(new_array, dtype=dtype, count=prod(shape)).view(shape)
out.is_paged = True
# assume the first added, will be the ones that are used first, so swap them in last
for t in self.paged_tensors[::-1]:
    prefetch_tensor(t, to_cpu)
```

