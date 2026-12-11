# google-deepmind/mujoco_warp (MJWarp)

## 개요
Warp 로 쓴 GPU MuJoCo. 처리량 지향(수천 world), Newton 프로젝트의 강체 솔버. relevance: core.

## 속도 주장
| 항목 | 값 | 출처 |
|---|---|---|
| humanoid, 8192 worlds, nconmax 24, njmax 64 | 2.73 M steps/s, jit 0.34 s | benchmarks/README.md (장비 미기재) |
측정은 `cli.unroll`이 매 스텝 동기화 후 시간 누적 → 보수적.

## 기법
1. **CUDA graph 캡처** (`cli.py::unroll`).
2. **조건부 graph 노드**: `solver.py`의 `wp.capture_while(nsolving, ...)`, `forward.py`의 `wp.capture_if(woke, ...)`. CUDA 12.4+.
3. **world별 조기종료 megakernel** (`_megakernel_round/_capacity/_solve_megakernel`): 남은 world 를 블록 1개씩 상주. 타원 원뿔·희소 Hessian 재구성은 별도 launch 가 더 빨라 제외(측정 주석). 비결정 atomics.
4. **레지스터 128 상한**: 32스레드×16블록 상주, 없으면 255·블록 절반.
5. **occupancy 기반 world당 스레드** (`warp_util.efc_threads_per_world`, 6 waves).
6. **linesearch 융합·3-alpha 동시 평가·지연 로드**(solver.py 설계 주석). shared memory 캐시는 실패.
7. **factory 특수화 + @cache_kernel**, `fuse_jv = nv<=50 and ...`, 아니면 side stream.
8. **dense/sparse 자동**: AUTO 에서 nv>32 → 희소.
9. **tile Cholesky / tile_reduce**, `block_cholesky.py`.
10. **고정 용량 + atomic append + overflow 플래그**.
11. **__fdiv_rn**: CPU 와 같은 정확 반올림 나눗셈.
12. **f32 잡음 바닥 허용오차** (`_ALPHA_NOISE_EPS`).
13. **island + sleep**.
14. **CI 커널 캐시**: `~/.cache/warp` 를 소스 해시 키로.

## 검증·측정
CPU 대조(`forward_test.py`), 비트 결정성(`determinism_test.py`), 커널 AST 분석기(`contrib/kernel_analyzer`), nightly CPU overflow 0, systemd 야간 GPU 스윕 → gh-pages. BENCHMARKS dict + replay npz.

## 반면교사
- 매 스텝 sync 타이밍, shared memory 캐시 실패.

## 학습에 쓰는 법
RL 스텝 전체 graph 캡처, 가변 반복은 장치 조건 노드, 수렴 world 제외, overflow 를 학습 로그에 표기, FP32 허용오차는 잡음 바닥.

## 출처
- https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py
- https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/warp_util.py
- https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/cli.py
- https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/io.py
- https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/forward.py
- https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/benchmarks/README.md
- https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/.github/workflows/nightly.yml
