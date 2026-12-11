# 캐시 키(허용오차)를 10의 거듭제곱으로 내림해 콜드 셋업 방지 (`cache-key-quantization`)

- 분류: `jit-compilation`
- 병목: `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- 근거: [src/warp_wrapper/core/jax_amg_solver.py · tolerance * 10.0 ** math.floor(...)](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/jax_amg_solver.py)
- 학습에 쓰는 법: jit/솔버 캐시 키에 연속값이 섞이면 매 호출 재컴파일된다 — 값을 몇 단계로 양자화해 캐시 적중을 유지한다.

```
The tightened tolerance is rounded down to a power of ten: jaxamg caches a
solver and its hierarchy per config string, so a tolerance for every solve
would pay a cold setup on each.
```

