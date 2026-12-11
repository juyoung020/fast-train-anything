# 기호 AST 구조 해시를 키로 jax.export 직렬화 산출물을 디스크 캐시 (`aot-export-structural-hash-cache`)

- 분류: `jit-compilation`
- 병목: `developer-time`, `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [OpenSCvx/OpenSCvx](../../analyses/OpenSCvx__OpenSCvx.md)

- 근거: [openscvx/utils/caching.py · get_solver_cache_paths / get_solve_batched_cache_path / hash_value_into](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/utils/caching.py), [docs/UnderTheHood/batching_jit_grad.md · solve_batched (save_compiled=True)](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/docs/UnderTheHood/batching_jit_grad.md)
- 학습에 쓰는 법: 프로세스마다 다시 내는 XLA 컴파일 비용을, 문제 구조 해시 키의 직렬화 캐시로 첫 실행 1회로 줄임(다중 워커 학습 시작 시간 단축)
- 함정: jax.export 에는 바깥 vmap 규칙이 없어 내보낸 산출물은 다시 vmap 불가 → 배치 축을 export 전에 라이브러리 안에서 적용(solve_batched)
- 함정: 사용자 함수(BYOF)는 바이트코드까지 해시에 넣어야 오래된 캐시를 잘못 읽지 않음

```
problem_hash = hash_symbolic_problem(symbolic_problem)
final_hasher.update(f"dt:{dt}".encode())
final_hasher.update(_hash_byof(byof))
dis_solver_file = solver_dir / f"compiled_discretization_solver_{final_hash}.jax"
```

