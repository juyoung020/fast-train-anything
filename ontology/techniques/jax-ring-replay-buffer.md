# 고정 크기 pytree 링 버퍼(.at[idx % size].set) + 장치 내 균등 샘플링 (`jax-ring-replay-buffer`)

- 분류: `memory-layout`
- 병목: `host-sync`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [keraJLi/rejax](../../analyses/keraJLi__rejax.md)

- 근거: [src/rejax/buffers.py · CircularBuffer.append / extend, ReplayBuffer.sample](https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/src/rejax/buffers.py)
- 학습에 쓰는 법: off-policy 알고리즘도 리플레이까지 jit 안에 넣어 호스트 왕복 제거
- 함정: 버퍼 크기가 크면 vmap 개체 수만큼 메모리 배 — README 가 버퍼 축소를 권장

```
idx = idx % self.size
data = jax.tree.map(lambda arr, b: arr.at[idx].set(b), self.data, batch)
next_index = (self.index + batch_size) % self.size
```

