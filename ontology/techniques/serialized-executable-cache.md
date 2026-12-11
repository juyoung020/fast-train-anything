# 입력 시그니처별 컴파일 실행 파일을 serialize_executable 로 저장, 다음 프로세스는 백그라운드 스레드에서 역직렬화해 바로 호출 (`serialized-executable-cache`)

- 분류: `jit-compilation`
- 병목: `developer-time`, `recompilation`
- 사용 저장소: 1개

## 사례

### [AI-Hypercomputer/maxdiffusion](../../analyses/AI-Hypercomputer__maxdiffusion.md)

- 근거: [src/maxdiffusion/aot_cache.py · cached_jit, save_pending, deserialize_and_load](https://github.com/AI-Hypercomputer/maxdiffusion/blob/b77ecf7db673a09846ea05dbfe033bfb412e6f64/src/maxdiffusion/aot_cache.py)
- 학습에 쓰는 법: 재시작·평가 프로세스 기동 때 수 초~수십 초 컴파일을 없앰(영속 캐시도 추적+lowering 은 매번 듦)
- 함정: execution_devices 를 메시 토폴로지 순서로 넘겨야 함(기본 jax.devices() 순서면 C++ abort)
- 함정: 역직렬화된 Compiled 는 입력 자동 reshard 안 함

```
A JAX persistent-compilation-cache hit still pays trace + lowering +
cache-key hashing on every process start (~seconds per big executable).
```

