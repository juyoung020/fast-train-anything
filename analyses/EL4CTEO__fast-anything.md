# EL4CTEO/fast-anything

커밋 `27cb75353acedd90265336cb78297d2052f60275` (1.8.2, 2026-12-09 push). MIT OR Apache-2.0. 로컬 마켓플레이스 사본은 53161c9(11-30), 설치 플러그인 캐시는 0.9.2 — 둘 다 구버전이라 HEAD 기준으로 분석.

## 개요
"앱 전체가 아니라 느린 5% 만" Rust 로. `scan`(프로파일·이식 가능성 순위) → `port`(실제 호출 최대 500개 기록, 한 함수짜리 crate + TASK.md) → 에이전트가 `src/lib.rs`/`src/port.rs` 작성 → `verify`(release 빌드 + 전 호출 재생) → `enable` → `bench`(A/A 대조) → `report`, CI 용 `check`. `go --agent claude|codex|<cmd>` 로 한 번에. 15개 언어(Python, JS/TS, Ruby, Java, Kotlin, Go, PHP, C, C++, **CUDA 호스트**, Swift, C#, R, PowerShell) + Android 는 순위만. MCP 도구 12개(`fast_scan` … `fast_doctor`, `fast_cuda_device`, `fast_cuda_trace`).

학습 가속과의 관련: **partial**. CUDA 쪽은 호스트 함수 이식과 실험적 Rust→NVPTX 링크, Nsight 캡처뿐이고 커널 최적화는 없다. 측정 통계(A/A 노이즈 밴드)와 홀드아웃이 tfa 에 바로 쓸 만하다.

## 속도 주장
| 앱 | 전→후 | 장비 |
|---|---|---|
| Python fuzzy dedupe | 4.91 s → 42 ms, 116× | i5-10500 12스레드, Win11 (독립 재현 i7-11700: 337×) |
| PHP / Go / TS | 55× / 21× / 20× | 동일 |
| Java | 3× (함수는 11×, 나머지 JVM 기동) | 동일 |
| C mandelbrot / C++ | 3.4× / 2.7× | GitHub Actions Linux |

## 기법
1. **2% 문턱과 callees/I/O 구분** (`src/hotspot.rs` `WORTH_IT=0.02`, `Hotspot::worth_it`) — 자체 시간(+덮는 헬퍼) 2% 미만이면 "time is in callees/I/O". `--calibrate` 로 프로파일러 오버헤드 측정.
2. **이식 차단 사유** (`blockers`, `pass_on_helper_blockers`, `covered_by`) — I/O·난수·전역·엔트리 스크립트, 데코레이터. 헬퍼의 차단은 호출자로 전파, 같은 시간의 이식 가능한 호출자가 있으면 그쪽이 덮음.
3. **실제 호출 기록 + 파생 케이스** (`src/python/runner.py` `edges`, `derive_edges`) — NaN, ±inf, -0.0, 0.0, 1e308, 5e-324, 빈 값, 축소 입력을 원본에 물어 답을 기록. 시간 제한, 64 MB 예산(Node).
4. **홀드아웃** (`src/backend.rs` `held`: `k % 5 == 4`) — 5번째마다 에이전트에게 숨기고 verify 때만 재생. 실패 피드백은 `(held out) f(…)` 로 가림.
5. **동등성 규칙** (`same`, `same_floats`) — rel 1e-9 + 리스트 최대 크기 기준 절대 허용, -0.0≠0.0, 3≠3.0, list≠tuple, dict 키 순서까지, NumPy shape·dtype·NaN 위치·부호 일치. 허용오차는 고정.
6. **A/A 대조 벤치** (`src/bench.rs` `order`, `verdict`, `Spread::band`) — 라운드마다 원본·원본·Rust 를 왼쪽 회전 순서로(드리프트를 모든 면에 고르게), 사이드별 워밍업 1. A/A 변화의 사분위(Python `statistics.quantiles(n=4)` 방식)로 밴드, Rust 변화 사분위가 밴드 밖일 때만 faster/slower, 아니면 noise. 벽시계로 판정, CPU 시간(유닉스 자식 rusage, Windows Job Object)은 참고. 원본 두 번의 출력이 다르면 inconclusive.
7. **CI check** (`src/check.rs`) — 활성 이식 재빌드·재생 → 앱 벤치. `output_mismatch` / `regression`(q1 > max(A/A 밴드, --max-slowdown)) / `inconclusive` / `pass`. 재생 실패 이식은 자동 비활성.
8. **호출당 속도 가드** (`src/pipeline.rs`) — Rust 가 호출당 느리면 enable 거부.
9. **원본 해시** (`src/state.rs` `Ctx::stale`, `src/sha256.rs`) — 원본이 바뀌면 stale.
10. **가역 교체** (`src/python.rs` `enable`/`shim`) — 원본 모듈 끝 표시 블록, BOM 보존 바이트 원복, `FAST_ANYTHING_DISABLE=1`.
11. **CUDA** (`src/cuda.rs`) — `cuda-trace`: `nsys profile --trace=cuda,nvtx --sample=none` 로 원본/현재 캡처. `cuda-device`(실험): `rustc --target=nvptx64-nvidia-cuda --emit=asm -C opt-level=3` → `ptxas` → `nvcc --device-c` 래퍼 → `nvcc --device-link --cubin`.

## 검증·측정
CI: fmt/clippy/test, npm 래퍼 node 테스트, 언어별 end-to-end(참조 이식본 `examples/*/reference/` 가 에이전트 대신), SwiftPM·Xcode. release: 5 타깃 빌드, `verify-tag`(태그 = Cargo.toml = 플러그인 매니페스트 2개 = npm = CHANGELOG `## 버전`), CHANGELOG 절을 릴리스 노트로, npm(@el4cteo/fast-anything + optionalDependencies 플랫폼 패키지)·crates.io 배포. `tests/plugin_manifests.rs` 가 매니페스트 버전 일치 검사.

## 반면교사
- 테스트 스위트를 프로파일 워크로드로 쓰기 — 대표 워크로드여야.
- 기록 파일 편집으로 verify 통과.
- 장치(ART) 시간과 호스트 시간 비교.

## 출처
- https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/bench.rs
- https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/check.rs
- https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/backend.rs
- https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/python/runner.py
- https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/hotspot.rs
- https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/cuda.rs
- https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/mcp.rs
