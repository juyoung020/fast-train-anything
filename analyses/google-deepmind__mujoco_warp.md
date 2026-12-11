# google-deepmind/mujoco_warp — MuJoCo의 Warp GPU 포트

## 개요
DeepMind+NVIDIA, Newton 일부. 처리량 위주(한 스텝 지연은 CPU MuJoCo가 낫다고 문서 명시). 씨앗 메모(work/seed_repo_notes) 기반 + 솔버·warp_util 소스 재확인.

## 속도 주장
| 출처 | 값 | 조건 |
|---|---|---|
| benchmarks/README.md 출력 예시 | humanoid 2,729,192 steps/s | nworld 8192, 장비 미기재 |

## 기법
1. **스텝 전체 CUDA graph** (`cli.py::unroll`).
2. **조건 그래프 노드**: `wp.capture_while(nsolving, while_body=_solver_iteration, …)`, sleep/wake는 `wp.capture_if`. 조건 그래프 안 커널은 `@cache_kernel`.
3. **꼬리 world 메가커널**: 남은 world ≤ 상주 용량(`block_size*min_grid_size // block_dim`)이면 world=블록 메가커널이 반복 루프를 커널 안에서. `MEGAKERNEL_THREADS_PER_SM = 512`(16블록×32 → 128 레지스터; 제한 없으면 255 레지스터, 블록 절반). 변경된 J 행 4개씩 공유메모리 스테이징.
4. **occupancy 기반 world당 스레드** (`efc_threads_per_world`): 6 wave, 워프 배수.
5. **커널 융합·3-alpha 동시 평가·지연 로드**; `fuse_jv = nv <= 50 and …`, 아니면 jv를 side stream에서. **실패 사례**: EFC 공유메모리 캐시 무효과.
6. **fp32 잡음 감안 허용오차** (`gtol_accept = max(gtol, _ALPHA_NOISE_EPS*|q1|)`).
7. **고정 용량 접촉 풀 + atomic append + overflow 검사**.
8. **dense/sparse·tile Cholesky·32×32 블록 Cholesky**.

## 검증
CPU parity(`forward_test.py`), 비트 결정성(`determinism_test.py`), kernel_analyzer, CPU 러너 CI.

## 반면교사
- 매 스텝 synchronize 후 시간 합산 → 처리량에 지연 섞임.
- 공유메모리 캐시가 항상 이득은 아님(측정으로 기각).

## 출처
- https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py
- https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/warp_util.py
- https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/collision_driver.py
- https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/forward.py
- https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/benchmarks/README.md
