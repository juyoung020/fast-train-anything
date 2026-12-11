# A 를 Hessenberg 로 한 번 분해, 주파수마다 (A-wI)\B 를 Givens 로 O(n²) 풀이 (`hessenberg-shifted-solve`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개

## 사례

### [JuliaControl/ControlSystems.jl](../../analyses/JuliaControl__ControlSystems.jl.md)

- 근거: [lib/ControlSystemsBase/src/freqresp.jl · freqresp! (hessenberg) / ldiv2!](https://github.com/JuliaControl/ControlSystems.jl/blob/ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8/lib/ControlSystemsBase/src/freqresp.jl)
- 학습에 쓰는 법: 같은 행렬에 여러 시프트·파라미터로 반복 풀이(주파수 스윕, 다중 dt 이산화)할 때 분해를 한 번만 하고 시프트 풀이만 반복.
- 함정: hessenberg 미지원 행렬 타입은 freqresp_nohess 로 대체(예외 타입이 줄리아 버전마다 다름)
- 함정: C 를 미리 complex 로 바꿔 mul! 할당을 없앰

```
F = hessenberg(sys.A); Q = Matrix(F.Q)
A = F.H; C = complex.(sys.C*Q); B = Q\sys.B
@inbounds for i in eachindex(w_vec)
    copyto!(Bc,B)
    ldiv2!(u, cs, A, Bc, shift = w) # solve (A-wI)X = B
    mul!(Ri, C, Bc, -1, 1)
```

