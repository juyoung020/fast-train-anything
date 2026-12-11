# 디스패처 기반 클래스는 호스트 가상 함수로 타입 소거하고, 장치 커널 안에서는 구체 타입으로 정적 호출해 GPU 가상 호출 제거 (`host-type-erasure-device-static-dispatch`)

- 분류: `kernel-structure`
- 병목: `branch-divergence`, `instruction-throughput`
- 사용 저장소: 1개

## 사례

### [idaholab/moose](../../analyses/idaholab__moose.md)

- 근거: [framework/include/kokkos/base/KokkosDispatcher.h · DispatcherBase](https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/include/kokkos/base/KokkosDispatcher.h)
- 학습에 쓰는 법: 여러 종류의 보상·관측 모듈을 GPU 에서 돌릴 때 장치 가상 함수 대신 호스트에서 타입을 골라 정적 커널로 발사한다.
- 함정: 추정: 새 객체 타입마다 템플릿 인스턴스가 늘어 컴파일 시간 증가

```
* Base class for Kokkos functor dispatcher.
* Used for type erasure so that the base class of functors can hold the dispatcher without knowing
```

