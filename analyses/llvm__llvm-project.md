# llvm/llvm-project — MLIR GPU 코드 생성 변환(일부)

커밋 `8368520b5b593d7da8c08a5d73d66d7e53c3c576`. 거대 저장소라 MLIR 변환 5개 파일만 읽었다. relevance partial(인프라), 단 요령은 레지스터·공유메모리 수준.

## 기법
### 1. 공유메모리 XOR 스위즐 (`smem-swizzle-bank-conflict`)
`NVGPU/Transforms/OptimizeSharedMemory.cpp::permuteVectorOffset`
```cpp
// 128B 라인, 128bit 벡터 기준
permuteEveryN = max(1, 128 / (dimSize(tgt) * elemBits / 8));   // 행이 짧으면 N행마다 패턴 변경
// bits[0:N] = 벡터 안 원소, bits[N:M] = 벡터 인덱스 → 행 인덱스 하위 (M-N) 비트로 XOR
permutedVectorIdx = xor(indices[tgtDim], (src & mask) << shift);
```
같은 버퍼의 모든 읽기·쓰기 인덱스를 함께 바꿔야 함. 열 크기 2의 거듭제곱 필수.

### 2. 루프 소프트웨어 파이프라이닝 (`modulo-scheduled-loop-pipelining`)
`SCF/Transforms/LoopPipelining.cpp` — 호출자가 연산별 단계를 주면 프롤로그/커널/에필로그 생성, 생산자-소비자 거리 검증. Triton·IREE 의 다단 적재가 이걸 쓴다.

### 3. cp.async 그룹 (`multistage-async-copy-pipeline`)
`NVGPU/Transforms/CreateAsyncGroups.cpp` — 연속 전역→공유 전송을 `device_async_copy` 로. 레지스터를 거치지 않음. passthru 마스크는 불가(0채움).

### 4. 공유메모리 승격 (`smem-promotion-subview`)
`Linalg/Transforms/Promotion.cpp` — 타일 부분 뷰를 빠른 메모리 버퍼로 복사.

### 5. 외적형 FMA 하강 (`register-blocked-microkernel`)
`Vector/Transforms/LowerVectorContract.cpp` — contract → K 방향 outerproduct 연쇄 → `vector.fma`.

## 검증
lit/FileCheck IR 테스트(`mlir/test/Dialect/NVGPU/`).

## 출처
- https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/NVGPU/Transforms/OptimizeSharedMemory.cpp
- https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/SCF/Transforms/LoopPipelining.cpp
- https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/NVGPU/Transforms/CreateAsyncGroups.cpp
- https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/Linalg/Transforms/Promotion.cpp
- https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp
