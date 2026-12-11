# 1차원 스레드 id 를 차원별 stride 로 나눠 다차원 인덱스로 복원(요소×qp×성분 등) (`flattened-multidim-thread-index`)

- 분류: `kernel-structure`
- 병목: `low-occupancy`
- 사용 저장소: 1개

## 사례

### [idaholab/moose](../../analyses/idaholab__moose.md)

- 근거: [framework/include/kokkos/base/KokkosThread.h · Thread](https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/include/kokkos/base/KokkosThread.h)
- 학습에 쓰는 법: env×에이전트×센서 같은 다중 축 작업을 한 번의 평탄 발사로 채워 GPU 점유율을 높인다.

```
return (tid / _strides[dim]) % _dims[dim];
```

