# 타일링된 linalg 연산의 피연산자 부분 뷰를 빠른 메모리(공유메모리) 버퍼로 승격하고 복사 삽입 (`smem-promotion-subview`)

- 분류: `cache-blocking`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [llvm/llvm-project](../../analyses/llvm__llvm-project.md)

- 근거: [mlir/lib/Dialect/Linalg/Transforms/Promotion.cpp · promoteSubViews / defaultAllocBufferCallBack](https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/Linalg/Transforms/Promotion.cpp)
- 학습에 쓰는 법: 타일 재사용이 있는 연산(GEMM·스텐실)은 타일을 공유메모리로 올려 반복 읽기를 그곳에서
- 함정: 동적 크기는 경계 상자(bounding) 크기로 할당 — 공유메모리 초과 위험

```
/// Default allocation callback function. This allocates a promoted buffer when
/// no call back to do so is provided. The default is to allocate a
/// memref<..xi8> and return a view to get a memref type of shape
/// boundingSubViewSize.
```

