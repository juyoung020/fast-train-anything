# GPU 커널 자체를 Enzyme autodiff_deferred 로 역방향 미분(커널 단위 AD) (`gpu-kernel-ad-enzyme`)

- 분류: `differentiation`
- 병목: `developer-time`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [omlins/ParallelStencil.jl](../../analyses/omlins__ParallelStencil.jl.md)

- 근거: [src/AD.jl · autodiff_deferred! / autodiff_deferred_thunk!](https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/AD.jl)
- 학습에 쓰는 법: 미분 가능한 GPU 시뮬 커널의 역전파를 손 adjoint 대신 커널 단위 AD로 생성.
- 함정: 반환 활동(3번째 인자)을 명시하면 GPU 컴파일 오류 — 래퍼가 자동 삽입.

```
@parallel configcall=f!(A, B, a) AD.autodiff_deferred!(Enzyme.Reverse, f!, Duplicated(A, Ā), DuplicatedNoNeed(B, B̄), a)
```

