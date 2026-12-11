# WARP_CACHE_PATH 를 영속 저장소로, 그라디언트 불필요 커널은 enable_backward=False 로 컴파일 단축 (`kernel-cache-in-ci`)

- 분류: `jit-compilation`
- 병목: `developer-time`, `recompilation`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: CI 에서 Warp 커널 캐시를 소스 해시 키로 복원 / WARP_CACHE_PATH 를 영속 저장소로, 그라디언트 불필요 커널은 enable_backward=False 로 컴파일 단축

## 사례

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [.github/workflows/nightly.yml · Restore Warp kernel cache](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/.github/workflows/nightly.yml)
- 학습에 쓰는 법: JIT 커널 캐시를 소스 해시로 보존해 반복 실행·CI 의 컴파일 시간을 없앤다.

```
path: ~/.cache/warp
key: warp-benchmarks-...-${{ hashFiles('uv.lock', 'mujoco_warp/**/*.py') }}
```

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [docs/guide/performance.rst · Reduce startup time](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- 학습에 쓰는 법: 클러스터 학습 작업마다 빈 커널 캐시로 시작하지 않도록 캐시 경로를 영속화.
- 함정: 전역 enable_backward 는 켜 둘 것(일부 기능이 순방향 중 기울기 필요)
- 함정: requires_grad=True 모델은 매 스텝 메모리·시간 증가

```
consider pointing the cache at persistent storage, using the WARP_CACHE_PATH environment variable
... set enable_backward=False per kernel or module. This shortens compilation but does not change step time
```

