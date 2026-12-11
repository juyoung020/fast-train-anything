# jax-md/jax-md — 미분 가능 분자동역학 (JAX)

## 개요
XLA(정적 shape) 위에서 동적 이웃 탐색을 하는 법의 교과서. 에너지 함수 → `jax.grad`로 힘. CPU/GPU/TPU 공용.

## 속도 주장
README에 수치 없음.

## 기법
### 1. 용량 배수 고정 버퍼 + 넘침 비트 (fixed-capacity-buffers)
`neighbor_list(..., capacity_multiplier=1.25)` → `max_occupancy = int(occupancy*1.25 + extra)`. 넘치면 `did_buffer_overflow`를 세우고 계속 진행, 사용자가 jit 바깥에서 확인해 `allocate`로 재할당(=재컴파일).

### 2. 스킨 기반 지연 재구성 (verlet-skin-lazy-rebuild)
```python
cutoff = r_cutoff + dr_threshold
threshold_sq = (dr_threshold / 2) ** 2
rebuild = jnp.any(dR_sq > threshold_sq)
return lax.cond(rebuild, ..., partial(neighbor_fn, max_occupancy=nbrs.max_occupancy), nbrs, lambda x: x)
```
상자 변형 시 SVD 최소 신장률로 문턱 보정.

### 3. 셀 리스트 (cell-list-binning)
셀 크기 ≥ 컷오프, 셀이 상자/3보다 작을 때만(그렇지 않으면 전체 후보가 더 쌈).

### 4. 이웃 형식 (neighbor-format-dense-sparse)
Dense `[N, max]` / Sparse 쌍 / OrderedSparse(i<j만, 대칭 절반).

### 5. TPU: 격자 합성곱 (grid-conv-for-irregular-tpu)
`tpu.py`: 입자를 복셀 칸에 넣고(칸당 오프셋+ID), 이웃 변위를 합성곱(또는 분리 합성곱 — 메모리 적고 연산 많음)으로. 입자는 오프셋이 칸 반을 넘으면 칸을 옮김.

## 학습에 쓰는 법
JAX 환경에서 접촉·근접 상호작용: 고정 용량 + 넘침 비트 + 스킨 재구성. vmap 배치에서는 lax.cond가 select로 바뀌는 점 주의(추정).

## 출처
- https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/partition.py
- https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/tpu.py
- https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/quantity.py
