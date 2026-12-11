# 디스크 영속 컴파일 캐시(+XLA 퓨전별 오토튠 캐시) (`persistent-compilation-cache`)

- 분류: `jit-compilation`
- 병목: `developer-time`, `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- 근거: [jax/_src/compilation_cache.py · get_file_cache, put (zstd/zlib 압축)](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/compilation_cache.py), [jax/_src/cache_key.py · get (모듈·플랫폼·XLA 플래그·컴파일 옵션·장치 구성 sha256)](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/cache_key.py), [docs/persistent_compilation_cache.md · jax_compilation_cache_dir, jax_persistent_cache_min_compile_time_secs, xla_gpu_per_fusion_autotune_cache_dir](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/persistent_compilation_cache.md)
- 학습에 쓰는 법: 학습 재시작·스윕마다 수십 초~분의 컴파일을 디스크 캐시로 건너뛴다.
- 함정: 캐시는 신뢰 영역 — 남이 쓸 수 있는 디렉터리 공유는 임의 코드 실행과 같음
- 함정: XLA 플래그·장치 구성이 키에 들어가 바꾸면 미스

```
jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update("jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir")
```

