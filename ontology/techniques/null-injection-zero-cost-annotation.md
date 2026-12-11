# 계측 함수 포인터가 도구 미주입 시 NULL — 주석 호출 비용을 분기 하나로, 초기화는 원자적 1회 (`null-injection-zero-cost-annotation`)

- 분류: `diagnose`
- 병목: `lock-contention`, `measurement-error`
- 사용 저장소: 1개

## 사례

### [NVIDIA/NVTX](../../analyses/NVIDIA__NVTX.md)

- 근거: [c/include/nvtx3/nvtxDetail/nvtxImplCore.h · nvtxMarkEx (nvtxGlobals.*_impl_fnptr)](https://github.com/NVIDIA/NVTX/blob/aeda87dd3a913acce29407b6555ddebff98a9e53/c/include/nvtx3/nvtxDetail/nvtxImplCore.h), [c/include/nvtx3/nvtxDetail/nvtxInit.h · nvtxInitOnce, NVTX_INJECTION64_PATH](https://github.com/NVIDIA/NVTX/blob/aeda87dd3a913acce29407b6555ddebff98a9e53/c/include/nvtx3/nvtxDetail/nvtxInit.h)
- 학습에 쓰는 법: 학습 코드에 환경 스텝·롤아웃·업데이트 범위를 상시로 달아 두고, 프로파일 때만 Nsight가 주입되게 한다
- 함정: 스레드 새니타이저가 의도된 경쟁을 보고함
- 함정: NVTX_DISABLE 매크로로 완전히 컴파일 제거 가능

```
nvtxMarkEx_impl_fntype local = NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).nvtxMarkEx_impl_fnptr;
if (local != NVTX_NULLPTR)
    (*local)(eventAttrib);
// 포인터 읽기엔 메모리 장벽 없음(성능), 오래된 값이면 init 경로가 다시 장벽을 친다
```

