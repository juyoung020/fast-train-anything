# pin-memory 복사 스레드는 torch.set_num_threads(1) 로 묶어 CPU 코어를 독점하지 않게 (`pin-memory-single-thread`)

- 분류: `thread-sync-reduction`
- 병목: `pcie-transfer`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [meta-pytorch/data](../../analyses/meta-pytorch__data.md)

- 근거: [torchdata/nodes/pin_memory.py · _pin_memory_loop](https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/pin_memory.py)
- 학습에 쓰는 법: 핀 메모리 스테이징 스레드 하나 + non_blocking H2D, 보조 스레드의 intra-op 스레드 수는 1

```
# This setting is thread local, and prevents the copy in pin_memory from
# consuming all CPU cores.
torch.set_num_threads(1)
```

