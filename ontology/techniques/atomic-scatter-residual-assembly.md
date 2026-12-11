# 요소별 국소 잔차·야코비안을 전역 벡터·행렬에 Kokkos::atomic_add 로 누적 (`atomic-scatter-residual-assembly`)

- 분류: `thread-sync-reduction`
- 병목: `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [idaholab/moose](../../analyses/idaholab__moose.md)

- 근거: [framework/include/kokkos/base/KokkosResidualObject.h · ::Kokkos::atomic_add](https://github.com/idaholab/moose/blob/ba2b5172d838898da94151003df28554b1280467/framework/include/kokkos/base/KokkosResidualObject.h)
- 학습에 쓰는 법: 그리드·접촉 누적 같은 scatter 를 처음 포팅할 때의 기본형, 경합이 크면 색칠·축소로 교체.
- 함정: 같은 dof 에 몰리면 원자 연산 경합 — 그래프 색칠 대신 원자 연산을 택한 단순형

