# google-deepmind/mujoco_warp (MJWarp)

- 분야: 범용 로봇 물리엔진(접촉 포함) / NVIDIA Warp, GPU
- 라이선스: Apache-2.0, 별 1,697. DeepMind + NVIDIA, Newton 프로젝트의 일부
- 아래 경로는 `mujoco_warp/_src/` 기준

## 속도 주장
| 항목 | 값 |
|---|---|
| 출처 | `benchmarks/README.md` 출력 예시 |
| 조건 | humanoid, 8192 worlds, `nconmax=24`, `njmax=64` |
| 값 | **2.73 M world-steps/s** (`nworld×nstep/run_time`) |
| 장비 | 적혀 있지 않음. 매일 밤 결과를 github.io에 올리지만 저장소 안엔 없음 |
- `doc/mjwarp/index.rst`: 처리량 위주, 한 스텝 지연은 CPU MuJoCo가 더 낫다. 하나로 연결된 60 DoF 이상 기구에서는 아직 약함
- `cli.unroll`이 **매 스텝 `wp.synchronize()`** 후 시간을 더함 → 스텝 지연이 처리량에 섞임

## 속도를 낸 방법
1. **CUDA graph로 스텝 전체 캡처** (`cli.py::unroll`): `with wp.ScopedCapture() as capture: fn(m,d)` 녹화 → `wp.capture_launch(graph)` 재생. 캡처 전 메모리 할당과 eager warm-up 1프레임 필수, `dt`·launch 차원이 바뀌면 재캡처
2. **조건부 graph 노드** (`solver.py`): `wp.capture_while(nsolving, while_body=_solver_iteration, ...)` — `nsolving`은 미수렴 world 수를 담는 device 배열, 0이면 탈출 → 수렴 판정에 호스트 동기화 없음. sleep도 `wp.capture_if(woke, ...)`. CUDA 12.4 이상 필요(`warp_util.py::check_toolkit_driver`), 커널 재컴파일 방지용 `@cache_kernel`
3. **world별 조기 종료 + 솔버 megakernel** (`solver.py::_megakernel_round`, `_solve_megakernel_launch`): 풀어야 할 world가 상주 용량보다 많으면 phase별 커널, 남은 world는 megakernel → "no world waits for the slowest one". `warp_util.efc_threads_per_world()`가 occupancy 기반으로 world당 스레드 수 결정(6 waves)
4. **커널 융합 + 컴파일 시점 특수화** (`solver.py` 약 1080행 설계 주석): linesearch의 `jv=J@search`·quad 계수·`qacc/Ma/Jaref` 갱신을 한 커널로(`nv≤50`일 때 `fuse_jv`), `cone_type`·`ls_iterations`를 factory 인자로 받아 분기 제거·루프 언롤, alpha 3개 동시 평가, 필요한 분기 안에서만 늦게 로드. **실패 사례**: EFC 데이터를 shared memory tile에 캐시한 것은 효과 없음
5. **tile 연산** : `wp.tile_reduce`로 cost/grad/hessian 리덕션(vec3 3개 → mat33 하나), 질량행렬은 `smooth.py::_tile_cholesky_factorize_block`에서 `tile_load_indexed`로 CSR→dense 블록 → `wp.tile_cholesky_inplace`(shared memory) → `tile_cholesky_solve`, 큰 Hessian은 `block_cholesky.py` 32×32 다중 블록. tile 크기가 컴파일 상수라 코드 복제("keep it in sync")
6. **dense/sparse 자동 선택** (`types.py`): `nv>60`이면 CSR. Aloha clutter(`nv=136`, 2048 worlds)에서 408 MB → 84 MB
7. **고정 용량 버퍼 + 전 world 공용 접촉 풀 + 원자적 append + overflow 플래그**: `nconmax`/`naconmax`/`njmax` 사전 할당, `collision_driver.py::_add_geom_pair`의 `cid = wp.atomic_add(ncollision_out, 0, 1)`, `forward.py::_check_overflow`. 한도 초과 접촉은 조용히 버려짐 → `mjwarp-testspeed --measure_alloc`, `--overflow_behavior=error`로 맞춤
8. **충돌 파이프라인 분리**: broadphase(`nxn_broadphase`, `sap_broadphase` — tile 정렬 / `wp.utils.segmented_sort_pairs`) → 쌍 유형별 narrowphase(primitive / convex GJK·EPA / SDF 각각 커널), `_aabb_filter`·`_obb_filter`
9. **island 솔버 + sleep** (`island.py`, `island_solver.py`, `sleep.py`의 `_tree_asleep` 조기 return)
10. **side stream** (`warp_util.side_stream()`): 캡처 중 의존 없는 stage를 두 번째 스트림으로 나눴다가 `wait_stream`으로 합침
11. **float32 + f32 잡음 감안 수렴 판정** (`solver.py` "set acceptance tolerance to avoid exceeding gtol in f32", `_ALPHA_NOISE_EPS`)

## 검증
- **CPU parity**: `forward_test.py` 등이 `mujoco.mj_step/mj_forward`와 필드별 `assert_allclose`(5e-5 수준), 모듈마다 `*_test.py` 짝
- **비트 결정성**: `determinism_test.py`가 `deterministic` 인자를 가진 커널 factory를 자동으로 찾아 두 번 실행 결과 비트 비교(접촉 순서 무관 필드만)
- **정적 분석**: `contrib/kernel_analyzer`가 pre-commit·PR에서 atomic 사용 등을 표시 (`# kernel_analyzer: ignore[atomic]`)
- **CI** (`.github/workflows/ci.yml`): CPU 러너에서 Warp CPU 백엔드로 pytest + `--debug_mode` 범위 밖 접근 검사. nightly는 전체 벤치를 `--nworld=1`로 돌려 "overflow 0" 확인
- **벤치 하네스**: `benchmarks/<scene>/__init__.py`에 `BENCHMARKS` dict(`nworld`, `nconmax`, `njmax`, `replay` npz 제어열), 외부 asset은 커밋 해시 고정. 출력: jit 시간, `steps_per_second`, `converged_worlds`, `event_trace` 계층별 시간
