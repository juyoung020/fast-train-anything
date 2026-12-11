# 공유메모리 타일 행 끝에 벡터 길이만큼 패딩(storage_align factor=8, offset=vec_len)해 뱅크 충돌 회피 (`smem-row-padding`)

- 분류: `memory-layout`
- 병목: `latency-bound`, `memory-bandwidth`, `uncoalesced-access`
- 사용 저장소: 3개

다른 이름: 공유메모리 2차원 타일에 열 1개 패딩해 뱅크 충돌 제거 / 공유메모리 alloc 의 가장 안쪽 차원을 paddingBits 만큼 늘려 2D 읽기 뱅크 충돌 감소 / 공유메모리 타일 행 끝에 벡터 길이만큼 패딩(storage_align factor=8, offset=vec_len)해 뱅크 충돌 회피

## 사례

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- 근거: [genesis/engine/solvers/rigid/constraint/solver.py · cholesky_packed_tile_shape](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/constraint/solver.py)
- 학습에 쓰는 법: 열 방향 읽기가 있는 작은 행렬 타일은 (n, n+1) 로 잡는다

### [apache/tvm](../../analyses/apache__tvm.md)

- 근거: [python/tvm/s_tir/dlight/gpu/matmul.py · Matmul.apply._cooperative_fetch](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/dlight/gpu/matmul.py)
- 학습에 쓰는 법: 직접 짠 커널에서 공유메모리 2D 타일을 열 방향으로 읽을 때 행 길이를 +벡터폭 패딩
- 함정: 패딩만큼 공유메모리 소비 증가 — XOR 스위즐은 추가 메모리 없음

```
block = sch.cache_read(main_block, index, "shared")
sch.compute_at(block, ko, preserve_unit_loops=True)
ty, tx, _, vec = sch.split(sch.fuse(*loops),
    factors=[config.block_size_y, config.block_size_x, None, vec_len])
sch.vectorize(vec)
if config.storage_align:
    sch.storage_align(block, 0, axis=1, factor=8, offset=vec_len)
```

### [iree-org/iree](../../analyses/iree-org__iree.md)

- 근거: [compiler/src/iree/compiler/Codegen/Common/GPU/GPUReduceBankConflicts.cpp · padAlloc](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/compiler/src/iree/compiler/Codegen/Common/GPU/GPUReduceBankConflicts.cpp)
- 학습에 쓰는 법: 직접 커널의 공유메모리 타일 행 길이에 4~8원소 패딩
- 함정: collapse_shape 사용자가 있으면 패딩 불가(연속성 깨짐)

```
/// Pad out the inner dimension of the `memref.alloc` op in order reduce the
/// chances to have bank conflicts when reading 2D shapes within shared memory.
int64_t paddingSize = paddingSizeBits / bitwidth;
shape.back() = shape.back() + paddingSize;
```

