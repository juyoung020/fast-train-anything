# 셀 해시 계산 → thrust::sort_by_key → 공유메모리에 앞 원소 해시까지 올려 경계에서 cellStart/cellEnd 기록 (`cell-list-binning`)

- 분류: `contact-collision`
- 병목: `algorithmic-complexity`, `memory-roundtrip`
- 사용 저장소: 2개

다른 이름: 셀 크기 ≥ 컷오프인 균일 격자에 입자를 해시해 이웃 후보를 27칸으로 제한, 셀이 상자/3 보다 작을 때만 사용 / 셀 해시 계산 → thrust::sort_by_key → 공유메모리에 앞 원소 해시까지 올려 경계에서 cellStart/cellEnd 기록

## 사례

### [jax-md/jax-md](../../analyses/jax-md__jax-md.md)

- 근거: [jax_md/partition.py · cell_list](https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/partition.py), [jax_md/partition.py · neighbor_fn (jnp.any(cell_size < _box / 3.0))](https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/partition.py)
- 학습에 쓰는 법: 다수 에이전트·입자의 근접 질의를 O(N^2) 에서 O(N)으로
- 함정: 작은 상자에서는 셀 리스트보다 O(N^2) 전체 후보가 나음 — 자동 판단

```
indices = jnp.array(jnp.floor(position / cell_size), dtype=i32)
```

### [projectchrono/chrono](../../analyses/projectchrono__chrono.md)

- 근거: [src/chrono_fsi/sph/physics/SphCollisionSystem.cu · calcHashD / findCellStartEndD](https://github.com/projectchrono/chrono/blob/795dff3cc702996b03ac7bac1fa8042d1eb2c81f/src/chrono_fsi/sph/physics/SphCollisionSystem.cu)
- 학습에 쓰는 법: 입자·에이전트 근접 탐색의 GPU 표준 패턴(해시→정렬→셀 범위)
- 함정: calcHashD 가 NaN·범위 밖을 printf 로 보고 — 디버그엔 좋으나 핫 커널 안 printf 는 레지스터·코드 크기 부담(추정)

```
extern __shared__ uint sharedHash[];  // blockSize + 1 elements
sharedHash[threadIdx.x + 1] = hash;
if (index > 0 && threadIdx.x == 0) sharedHash[0] = gridMarkerHashD[index - 1];
__syncthreads();
if (index == 0 || hash != sharedHash[threadIdx.x]) { cellStartD[hash] = index; ... }
```

