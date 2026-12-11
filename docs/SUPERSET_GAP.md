# tfa 상위 호환 격차 분석 (rust-anything · fast-anything)

목표: tfa 가 두 도구의 기능을 **빠짐없이 포함하고** 그 위에 학습·시뮬·GPU 가속을 얹는 것.
분석은 코드 읽기만(설치·실행 없음). 기준 커밋:

| 도구 | 버전 | 커밋 | 온톨로지 기록 |
|---|---|---|---|
| rust-anything | 5.3.1 | `3bccc0f4bd2af69c12e742b23e511aded533cb47` | `ontology/repos/erkamyaman__rust-anything.yaml`, `analyses/erkamyaman__rust-anything.md` |
| fast-anything | 1.8.2 | `27cb75353acedd90265336cb78297d2052f60275` | `ontology/repos/EL4CTEO__fast-anything.yaml`, `analyses/EL4CTEO__fast-anything.md` |
| tfa (지금) | — | `harness/src/{main,tools,validate,aggregate,model}.rs`, `docs/HARNESS.md` | — |

로컬 사본은 둘 다 구버전이다(rust-anything crates.io 5.1.0, fast-anything 마켓플레이스 53161c9·플러그인 캐시 0.9.2). 아래는 GitHub HEAD 기준.

---

## 1. rust-anything 기능 목록

### 1.1 작업 루프
단위 하나마다: `profile → analyze → bridge → record → (src/port.rs 작성) → build → diff → bench → shadow → gate`, 통과 후 `enable`, `report`. 앱 전체는 그 위에 `app record → app front-door → (단위별 루프) → app wire → obligations --check → app lift`, 이후 `app drift`. 새 앱은 `new → (사용자) spec approve → spec check`.

- **profile**: 실제 명령을 언어 프로파일러로(node, python, `go test -bench`, java JFR, ruby). 포함 시간 순위, 호출자, 호출 수, "같이 옮길 것/배치할 것" 조언, 소스맵으로 TS 원본 줄 표시, 이미 컴파일된 코드(numba·Cython·jax.jit) 따로 표시. C·Kotlin·PHP·C#·PowerShell·Swift 는 거부하고 대체 프로파일러 안내.
- **analyze**: 단위, 이식 순서(wave), 위험(file:line), 단위별 브리지, 의존성→crate 적합도, `start_here`. `--whole-app` 이면 진입점·형태(cli/server/library)·결정 목록(추천 답 포함).
- **bridge**: crate 생성(napi-rs / wasm-bindgen / PyO3 / C ABI / cgo / magnus / JNI / JSON 디스패처). 절대 덮어쓰지 않음, `kept`(원본에 남는 export 와 이유), `--batch fn:param`, `--end-state replace|bindings|scaffold`, `--allocator`.
- **record**: 타입 기반 생성 입력(기본 200/함수: 비ASCII, 이모지, -0, NaN, 정규식 함정), `--inputs`, `--from-tests -- <테스트 명령>`, 클래스 상태 탐색, `pin_clock`(시간·난수 고정), `sandbox`(네트워크 차단·읽기 전용·CPU/메모리 제한), `allow_dropped`. 기록 = `cases.jsonl` + 지문 `recorded-from.json`.
- **diff**: 불일치 그룹화, 첫 차이 위치, 가능 원인 라벨, `--fn`, `--group/--show`, `--redact`, `--write/--prune-known-failures`, `trend.stalled`.
- **bench**: 원본 vs 이식본(횡단 포함) + 이식본 단독 + 횡단 비용, `min_ms`, `--explain`, `--counts`(할당·런타임 호출), `--instructions`(callgrind), `--baseline`, 기계 부하·Node 버전 경고, 판정(ship / keep / speed up / port bigger).
- **fuzz**: 새 시드 차분 테스트, `--time`, `--keep`, `--generator <cmd>`, `--journal`(shadow 저널을 케이스로).
- **shadow**: 원본·이식본 동시 실행, `MODE=old|shadow|new`, 단위별 킬 스위치, `--sample/--until/--side-effects`, 불일치 저널.
- **gate**(완료 정의): fmt, clippy -D warnings, cargo test, unsafe SAFETY, 미구현 없음, 빌드, API 존재, 기록 일치, held-out 일치, 기록값 하드코딩 금지, 원본·타 프로그램 실행·기록 읽기 금지, 테스트/assert 감소 금지, 기록 지문 유효, 의도적 실패 지점 모두 실패 케이스로 도달, unwrap/panic 금지, 줄 수 상한(원본×3+50), 표준 라이브러리 손복제 탐지, 성능 예산(`gate-settings.json`), 선택적 Anneal 증명. `progress`·`--history`.
- **enable/disable**: 원본 파일에 표시 블록, 바이트 원복, `RUST_ANYTHING_MODE=old`, 단위별 env. 감사 로그.
- **report**: `report/REPORT.md` + `card.svg`, 같은 실행에서 잰 숫자만.

### 1.2 CLI 명령 (MCP 도구와 1:1, 같은 옵션)
MCP 도구 34개: `analyze, bridge, refresh, record, explore, build, diff, profile, go, enable, disable, report, bench, fuzz, shadow, map, log, cases, rules, package, gate, selftest, app_record, app_replay, app_front_door, app_wire, result, obligations, obligations_check, obligations_fallbacks, app_lift, app_drift, new, spec_check`.
CLI 전용: `setup`(Claude Code·Codex·Cursor·Gemini CLI·OpenCode 에 MCP·스킬 등록, `--remove/--dry-run`, 백업), `doctor`(런타임·에이전트·MCP 점검과 고치는 명령), `clean`, `mcp`, `explain <topic>`/`brief <crate>`(문서를 몇 KB 로 답해 컨텍스트 절약), `spec approve`(사용자만, MCP 도구 없음), `obligations waive/attest`(사용자 결정, 도구 없음), `app shadow`, `record --again`.

주요 매개변수(대표): `record{crate, count, inputs, float_tolerance, allow_large_tolerance, ignore_key_order, messages, test_command, pin_clock, sandbox, allow_dropped, explore_states, explore_depth}`, `gate{crate, accept_known_diffs, accept_smaller_recording, accept_dropped, held_out_cases, held_out_seed, accept_known_failures, accept_missing_baseline, history}`, `bench{crate, min_ms, explain, counts, instructions, baseline}`, `fuzz{crate, cases, seed, time, keep, generator, journal}`, `go{root, command, agent, function, count, rounds, min_cases}`.

### 1.3 MCP 서버 특성
- 결과는 `structuredContent` + 실패 시 `isError: true`, `verdict: "fail"`, 항목별 `fix`.
- 도구 annotations(`readOnlyHint`, `destructiveHint`), 진행 알림 `notifications/progress`.
- **prompts**: `port_unit`, `port_whole_app`(스킬 본문을 프롬프트로). **resources**: 스킬 파일들.
- **전달 예산**: 32,768 바이트 넘는 결과는 요약 + `delivery.result_id`, `result` 도구로 JSON pointer·match·페이지 조회(7일 보관).
- `docs/tools.md` 를 도구 목록에서 테스트로 생성(`UPDATE_TOOLS_DOC=1 cargo test --test tools`).

### 1.4 패키징
- `plugin/.claude-plugin/plugin.json`(name, version, author, homepage, license, keywords, privacy/terms URL), `plugin/.codex-plugin/plugin.json`(+`skills`, `mcpServers`, `interface{displayName, shortDescription, category, logo}`), `plugin/.mcp.json`(`rust-anything mcp`), `plugin/skills/rust-anything/{SKILL.md, whole-app.md, new-app.md, languages/*.md}`.
- 마켓플레이스: `.claude-plugin/marketplace.json`(source `./plugin`), `.agents/plugins/marketplace.json`(Codex, policy), `directory/`(디렉터리 등록용 사본), 루트 `skills/` 사본, 루트 `.mcp.json`.
- MCP 레지스트리 `server.json`(npm 패키지, stdio, 인자 `mcp`).
- GitHub Action `action.yml`: npm 설치 후 crate 별 `gate`.

### 1.5 기록·재생과 동등성
- 채널: 반환, 예외(클래스 기본, `messages` 시 문구; Go·C·Swift 는 문구), 호출 후 인자, stdout.
- 마커: `$utf16`, `$bigint`, `$date`, `$float` 등으로 언어 값을 JSON 에 보존.
- 부동소수: `|e−a| ≤ tol·max(|e|,|a|,1)`, 1e-6 초과는 명시 허가, crate 에 저장.
- 의도된 차이 `known-diffs.jsonl`(사라지면 실패), 남은 실패 `known-failures.txt`(통과하면 실패 = 래칫).
- 기록 지문: FNV-1a + 파일별 sha256, 원본 변경·케이스 편집·누락 감지. `map --check` 는 원본이 바뀐 이식 있으면 exit 1.

### 1.6 벤치 통계·출처
호출당 ns 를 `min_ms` 이상 반복해 평균, 이식본 단독을 Rust 안에서 따로(`port_ns`), 차이 = 횡단(`crossing_ns`). 할당 수(전역 할당자 계수), callgrind 명령어 수. 기계: load average·코어 수·Node 버전과 `engines.node`. 예산 검사는 "같은 이식 버전"의 마지막 bench 로만. **반복 간 분산·A/A 대조는 없음.**

### 1.7 게이팅 규칙과 정직성 장치
- 스킬: "gate 통과 전 완료 금지", "Never loosen a verdict", `accept_*`·tolerance·`--force` 는 사용자만, 느슨해진 항목은 판정 첫 줄에 출력하고 보고에 인용.
- `rust/RULES.md`: 사용자 교정 누적, 모든 프롬프트 포함.
- `trend.stalled`: 3회 무진전 → 중단하고 질문.
- "Review before done": 다른 모델/새 에이전트 리뷰를 케이스로 변환.
- 다중 에이전트: `rust/MAP.md` 에 claim(2시간 미갱신 시 소멸).
- 감사 로그 `rust/audit.jsonl`, 이식 지도 `rust/PORT_MAP.md`.
- selftest: 틀린 이식 17종을 심어 검사기 자체 검증.

### 1.8 언어
TS/JS, Python, C, Go, Ruby, Java, Kotlin, PHP, C#, PowerShell, Swift (Android JNI 빌드·기기 기록 포함). profile 은 TS/JS·Python·Go·Java·Ruby, shadow 는 PHP·C#·PowerShell·Swift 제외. 언어별 함정 문서 `languages/*.md`.

### 1.9 문서·테스트·배포
- 문서: README(+28개 언어 번역), `docs/{how-it-works, tools(생성), STATUS, pitfalls, porting-guide, types, inputs, packaging, rollout, evals, faq, privacy, real-world…}`, `DECISIONS.md`, `CLAUDE.md`(@pitfalls, 끝내기 전 fmt/clippy/test·STATUS 갱신), `docs/audit/` 자기 감사.
- 테스트: `tests/*.rs` 93개(plugin, skill, tools, selftest, security_regressions, silent_skips…), `evals/`(go/py/ts textkit + heldout), `scripts/skill-eval`.
- CI: fmt/clippy/test, 비밀 검사, 모든 데모 gate, Windows·PowerShell 잡. 릴리스: 5 타깃, 태그=Cargo.toml 확인, .deb, GitHub release, Homebrew, npm·crates.io trusted publishing.

---

## 2. fast-anything 기능 목록

### 2.1 작업 루프
`scan → port → (에이전트 작성) → verify → enable → bench → report`, CI 는 `check`. `go --agent claude|codex|<cmd> --top N --attempts 3 --runs 5 --samples 500 -- <cmd>` 가 전부 한 번에.

- **scan**: 언어별 프로파일러, 총/자체 시간, 2% 문턱(`WORTH_IT`), "time is in callees/I/O", 이식 차단 사유, `--duration`(서버·GUI), `--calibrate`(프로파일러 오버헤드), `--explain`(실행 없이 설정 확인), `--keep-failed`(Python), `--android <pkg>`(simpleperf 순위만).
- **port**: 앱을 다시 돌려 실제 호출 최대 500개 기록, `.fast/ports/<id>/` 에 스텁 + `TASK.md`(편집 파일, 실제 인자·반환 예), `--agent` 로 바로 작성.
- **verify**: release 빌드 + 전 호출 재생(기록·엣지·축소·홀드아웃), `--all`.
- **enable/disable**: 원본 모듈 끝 표시 블록, 바이트 원복, `FAST_ANYTHING_DISABLE=1`, Rust 가 호출당 느리면 enable 거부.
- **bench**: 앱 전체 벽시계·CPU, A/A 대조 회전 라운드.
- **check**: 재빌드·재생 + 벤치 → pass/regression/output_mismatch/inconclusive, `--max-slowdown`.
- **import**(Android 증거: gfxinfo, json, perfetto, simpleperf), **report**(md + SVG, `--require-device`), **status**, **doctor**, **languages**, **build**, **clean [--all]**, **cuda-device**, **cuda-trace**.

### 2.2 CLI·MCP
MCP 도구 12개(모두 `path` 공통): `fast_scan{command[], duration, calibrate, android, device}`, `fast_port{id, samples}`, `fast_verify{id}`, `fast_enable{id, force}`, `fast_disable{id}`, `fast_bench{runs}`, `fast_cuda_device{rust, wrapper, arch}`(필수), `fast_cuda_trace{original}`, `fast_report`, `fast_status`, `fast_languages`, `fast_doctor`.
CLI 전용: `go`, `check`, `import`, `build`, `clean`, `replay`(내부). 모든 주요 명령 `--json`.
MCP 응답은 텍스트 JSON + 실패 시 `isError`(structuredContent·annotations·prompts·resources 없음).

### 2.3 패키징
루트가 곧 플러그인: `.claude-plugin/{plugin.json, marketplace.json(source "./"), icon.png}`, `.codex-plugin/plugin.json`(`interface.defaultPrompt` 포함), `.agents/plugins/marketplace.json`, `.mcp.json`(`fast-anything mcp`), `skills/fast-anything/SKILL.md`(37줄), **`commands/fast.md`**(슬래시 명령 `/fast <앱 실행 명령>`). `tests/plugin_manifests.rs` 가 매니페스트 버전 일치 검사.

### 2.4 기록·재생
실제 워크로드 호출 500개 + 원본이 답한 엣지(NaN, ±inf, -0.0, 0.0, 1e308, 5e-324, 빈 값) + 축소 입력. **5번째마다 홀드아웃**(에이전트 비공개, 실패 값도 가림). 동등성: rel 1e-9 + 리스트 최대 크기 기준 절대 허용(고정), -0.0≠0.0, 3≠3.0, list≠tuple, dict 키 순서, NumPy shape·dtype·NaN 위치. 원본 sha256 으로 stale.

### 2.5 벤치 통계
라운드마다 `[원본, 원본(대조), Rust]` 를 `rotate_left(round % 3)` 순서, 사이드별 워밍업 1(기본 5라운드 = 원본 11·Rust 6회). 쌍대 % 변화의 중앙값·사분위, A/A 사분위 = 노이즈 밴드, 밖일 때만 faster/slower. CPU 시간(자식 rusage / Windows Job Object), CPU 모델·스레드 수, 원본 출력 가변 검출.

### 2.6 게이팅·정직성
verify 전부 일치 전 enable 불가, 호출당 느리면 불가, 기록 편집 금지(스킬), 원본 함수 직접 수정 금지, 홀드아웃. 규칙 파일·래칫·감사 로그·selftest 는 없음.

### 2.7 언어
Python, JS/TS(node/bun/deno), Ruby, Java(+Maven/Gradle), Kotlin, Go, PHP, C, C++, **CUDA 호스트**, Swift(SwiftPM/Xcode), C#, R, PowerShell(7/5.1). Android 는 순위만. 로드맵 `docs/LANGUAGES.md`.

### 2.8 문서·테스트·배포
문서는 README, `docs/LANGUAGES.md`, CHANGELOG 뿐. CI: fmt/clippy/test, npm 래퍼 테스트, 언어별 end-to-end(참조 이식본이 에이전트 대신). 릴리스: 5 타깃, `verify-tag`(태그 = Cargo.toml = 매니페스트 2개 = npm = CHANGELOG `## 버전`), CHANGELOG 절 = 릴리스 노트, npm `@el4cteo/fast-anything`(optionalDependencies 플랫폼 패키지), crates.io.

---

## 3. 비교표

| 기능 | rust-anything | fast-anything | tfa 지금 | tfa 가 추가할 것 |
|---|---|---|---|---|
| 핫스팟 프로파일 | `profile`(5개 언어, 포함 시간, 조언, 이미 컴파일 표시) | `scan`(15개 언어, 자체/총, 2% 문턱, 차단 사유, calibrate, duration) | 없음(온톨로지 `layered-profiling` 지식만) | `tfa profile -- <cmd>`: py-spy/cProfile·perf·nsys·torch.profiler 결과를 표준 JSON 으로, **GPU 시간/호스트 동기화/데이터로더 대기** 분리, 2% 문턱 + callees/I/O 구분 |
| 계획 | `analyze`(wave, 위험, crate 적합도, start_here) | 없음(scan 순위가 곧 계획) | `tfa query --bottleneck` | `tfa plan`: 프로파일 → 병목 분류 → 온톨로지 기법 후보(근거 링크) → 단위·순서 |
| 브리지 생성 | 11개 언어 FFI 스캐폴드, batch, end-state | 15개 언어 한 함수 crate + TASK.md | 없음 | `tfa bridge`: 대상 백엔드 C++/CUDA/Rust/Triton, PyTorch C++ ext·pybind11·ctypes·NVRTC, TASK.md 생성. 두 도구의 Rust 경로는 위임 가능 |
| 원본 기록 | 생성 입력·inputs·from-tests·상태 탐색·pin_clock·sandbox | 실제 호출 500 + 엣지·축소 | 없음 | `tfa record`: 함수 호출 + **텐서(npz/safetensors) 입출력**, RNG 시드·장치 상태 고정, 실제 학습 실행에서 샘플링 |
| 재생 대조 | `diff`(그룹·원인·위치·redact) | `verify` | 없음 | `tfa diff`: 텐서별 max abs/rel/ULP, 위치, 원인 라벨(FMA, 축약 순서, TF32, 비결정 원자연산) |
| 부동소수 판정 | 상대 tol(사용자, 1e-6 상한 허가) | 고정 rel 1e-9 + 리스트 최대 scale | 없음 | **수치 동등성 정책**: dtype 별 기본(fp32/bf16/fp16), abs+rel+ULP, 피크 대비, 궤적 누적 오차, 통계 동등성(보상 분포·학습 곡선) |
| held-out | gate 의 새 시드·변형·재탐색 | 5번째마다 숨김 | 없음 | 둘 다: 기록 일부 비공개 + 새 시드 생성 입력 |
| 차분 퍼징 | `fuzz`(시드·시간·keep·generator·journal) | 없음 | 없음 | `tfa fuzz`: 무작위 상태·행동·시드로 원본/최적화 동시 실행 |
| 클래스 상태 탐색 | `explore` | 없음 | 없음 | 환경 상태 머신(reset/step) 탐색으로 대체 |
| 그림자 실행 | `shadow`(모드·샘플·저널) | 없음 | 없음 | `tfa shadow`: 학습 중 N 스텝마다 원본 경로 병행, 오차 저널 |
| 가역 교체 | `enable/disable`(표시 블록, env) | 동일 + `FAST_ANYTHING_DISABLE` | 없음 | `tfa enable/disable` + `TFA_MODE=old` |
| 벤치(미시) | 호출당 ns, port/crossing 분해, 할당·명령어 | 없음 | 없음 | `tfa bench --micro`: 커널 시간(CUDA event), 런치·동기화·H2D 분해 |
| 벤치(앱) | 없음 | A/A 회전 라운드, 사분위 밴드, CPU 시간 | `tfa bench`(warmup·repeat·metric·provenance), `compare`(편차 10% 경고) | A/A 대조 + 회전 순서 + 사분위 판정을 `bench/compare` 에 추가, 지표(SPS·tokens/s) 기준 판정 |
| 측정 출처 | 기계 부하·코어·Node | CPU 모델·스레드·OS | git rev·dirty·GPU·GPU 사용률·OS | 둘의 항목 + 부하 평균·CPU 모델·드라이버·CUDA·클럭·전원 상태 |
| 성능 예산 | `gate-settings.json` 함수별 | `check --max-slowdown` | 없음 | `tfa.toml [budgets]` 지표별 하한·배수 |
| 완료 게이트 | `gate`(20개 가까운 검사) | verify 통과 + 호출당 빠름 | `validate --strict`(온톨로지만) | `tfa gate`: 빌드·린트·테스트·수치 동등성·held-out·하드코딩 금지·원본 호출 금지·예산·**학습 결과 동등성(같은 시간 승률/손실)** |
| CI | `action.yml` | `check` | 없음 | `tfa check` + GitHub Action |
| 검사기 자기검증 | `selftest` 17종 | 없음 | 없음 | `tfa selftest`: 상수 반환 커널, 기록값 표, NaN 삼킴, 동기화 빠진 측정 등 |
| 래칫 | known-failures / known-diffs | 없음 | 없음 | 동일 파일 형식 |
| 기록 지문·stale | FNV+sha256, `map --check` | sha256 stale | `check-evidence`(온톨로지 경로) | 원본 소스·데이터·설정 해시 |
| 감사 로그·지도 | audit.jsonl, PORT_MAP.md, `log`, `map` | status | 없음 | `.tfa/audit.jsonl`, `tfa map/log` |
| 규칙 파일 | RULES.md + `rules --add` | 없음 | 메모리(사용자 측) | `.tfa/RULES.md` + `tfa rules` |
| 정체 감지 | trend.stalled | `--attempts 3` | 없음 | 둘 다 |
| 에이전트 위임 | `go --agent` | `go --agent`, `port --agent` | 없음 | `tfa go --agent claude|codex|<cmd>` |
| 앱 전체 이식 | app record/replay/front-door/wire/lift/drift, obligations | 없음 | 없음 | 범위 밖이 기본. 상위 호환을 위해 rust-anything 위임(`tfa port --backend rust-anything`) |
| 새 앱 스펙 우선 | new / spec approve / spec_check | 없음 | 없음 | 위임 또는 `tfa new`(새 학습 파이프라인 스펙) |
| 패키지 생성 | `package`(maturin, npm 플랫폼) | 없음 | 없음 | 위임; tfa 자체는 wheel/ext 빌드만 |
| MCP 서버 | 34 도구, structuredContent, annotations, prompts, resources, 전달 예산 | 12 도구, 텍스트 JSON | **없음** | `tfa mcp` (아래 목록) |
| 플러그인 매니페스트 | Claude·Codex·directory·marketplace·server.json | Claude·Codex·marketplace·commands | **없음** | 전부 |
| 슬래시 명령 | 없음 | `commands/fast.md` | 없음 | `commands/tfa.md` |
| 스킬 | SKILL + whole-app + new-app + languages/ 11 | SKILL 1개 | `skill/`(작성 중, 파일 없음) | SKILL + 분야별(rl-env, llm, sim, kernels) + 온톨로지 조회 절차 |
| setup/doctor | setup(5개 에이전트), doctor | doctor, languages | 없음 | `tfa setup`, `tfa doctor`(CUDA·nvcc·nsys·ncu·드라이버·GPU 점유) |
| 컨텍스트 절약 | explain/brief, result 페이지 | 없음 | `query` | `tfa explain <technique>`, 결과 예산 |
| CUDA | 없음 | 호스트 함수 이식, cuda-device(nvptx), cuda-trace(nsys) | 온톨로지 기법 수백 개 | 커널 최적화 본체(아래 4장) |
| Android | JNI 빌드·기기 기록 | simpleperf 순위, import | 없음 | 비목표(위임) |
| 문서 생성 | tools.md 테스트 생성 | 없음 | CATALOG 등 `tfa build` 생성 | tools.md 생성 추가 |
| 테스트·evals | 93 테스트 + evals + skill-eval | 단위 + e2e | 없음 | 하네스 테스트 + 예제 학습 e2e |
| 배포 | crates.io, npm, brew, deb, Action, MCP registry | npm, crates.io, verify-tag | 로컬 빌드만 | 비공개 유지, 공개 전환 시 둘의 릴리스 형식(verify-tag 포함) |

---

## 4. tfa 구현 우선순위

### P0 — 에이전트가 쓸 수 있는 껍데기 (없으면 상위 호환 논의 불가)
1. **`tfa mcp`** (stdio, `harness/src/mcp.rs`): `structuredContent` + `isError` + `verdict`, annotations, 결과 예산(32 KB 넘으면 `result` 로 페이지). 도구 이름 `tfa_*`:
   `tfa_profile, tfa_plan, tfa_query, tfa_explain, tfa_record, tfa_diff, tfa_fuzz, tfa_bench, tfa_compare, tfa_gate, tfa_enable, tfa_disable, tfa_shadow, tfa_report, tfa_status, tfa_rules, tfa_log, tfa_doctor, tfa_selftest, tfa_result`. prompts `speed_up_training`, `port_kernel`; resources = 스킬 파일.
2. **플러그인 배치**(루트=플러그인, fast-anything 방식):
   ```
   .claude-plugin/plugin.json, marketplace.json, icon.png
   .codex-plugin/plugin.json        (interface.defaultPrompt)
   .agents/plugins/marketplace.json
   .mcp.json                         {"tfa": {"command": "tfa", "args": ["mcp"]}}
   commands/tfa.md                   /tfa <학습 실행 명령>
   skills/training-fast-anything/SKILL.md, workflow.md, numerics.md, domains/{rl-env,llm,sim,kernels}.md
   harness/tests/plugin_manifests.rs (버전 일치)
   ```
3. **`tfa doctor` / `tfa setup`**: Rust·nvcc·nsys·ncu·드라이버·Python·torch 버전, GPU 사용 중 여부(다른 학습 세션), 에이전트 등록.

### P1 — 검증 루프 (두 도구의 핵심)
4. **`tfa record`**: 함수 호출 기록(인자·반환·예외·변경 인자) + 텐서 입출력을 `.tfa/<unit>/cases/` 에 npz, 지문(소스·설정·데이터 sha256). 실제 실행 샘플링(최대 N) + 엣지(NaN, ±inf, -0, denormal, 빈 배열, 큰 배치) + held-out(5번째마다 비공개 + 새 시드).
5. **`tfa diff`**: dtype 별 기본 허용오차 표(fp64 1e-12, fp32 1e-6 rel·ULP 4, bf16/fp16 1e-2), `--atol/--rtol/--ulp`, 피크 대비 모드, 1e-3 초과는 `--allow-large-tolerance`, 그룹화·첫 위치·원인 라벨, `known-diffs.jsonl`/`known-failures.txt` 래칫. **정확 일치가 아니라 수치 동등성**이 기본(정수·인덱스·마스크는 정확).
6. **`tfa gate`**: 빌드·테스트·diff·held-out·하드코딩 금지(기록 텐서 상수 탐지)·원본 호출 금지·테스트 감소 금지·예산·stale. 느슨해진 항목은 판정 첫 줄. 실패면 종료 코드 1.
7. **`tfa bench` 확장**: A/A 대조 회전 라운드 + 사분위 노이즈 밴드 판정(fast-anything), 미시 모드 `--micro`(CUDA event, 런치·동기화·복사 분해 = rust-anything 의 port/crossing 분해의 GPU 판), CPU 시간, 부하 평균·CPU 모델 출처. 현재 `compare` 의 10% 편차 경고는 유지.
8. **`tfa check`** + `action.yml`: 재생 + 벤치 + 예산, pass/regression/mismatch/inconclusive.

### P2 — 정직성·운영
9. `.tfa/RULES.md` + `tfa rules --add`, `trend.stalled`(3회 무진전), `accept_*` 는 사용자만이라는 스킬 문구.
10. `tfa selftest`: 틀린 최적화를 심어 검사기 검증(상수 출력, 기록 표, NaN 무시 비교, sync 없는 타이밍, 워밍업 포함 타이밍, 다른 시드).
11. `tfa enable/disable` + `TFA_MODE=old`, `tfa shadow`(학습 중 샘플 스텝 병행), `.tfa/audit.jsonl`, `tfa map/log/status`.
12. `tfa fuzz --time --keep --seed`.
13. `tfa report`(REPORT.md + card.svg, 같은 실행 숫자만, 출처 포함).
14. `tfa go --agent`: profile → plan → record → TASK.md → (에이전트) → diff → gate → bench → enable, 시도 횟수 제한.

### P3 — 상위 호환 완성(위임)
15. `tfa port --backend rust-anything|fast-anything`: 일반 CPU 핫 함수의 Rust 이식은 두 도구를 하위 백엔드로 호출하고 결과(JSON)를 tfa 감사 로그·보고에 통합. 앱 전체 이식(app_*), 새 앱(new/spec), package, Android 는 이 경로로만 제공.
16. `tfa profile` 의 언어 범위를 fast-anything 수준(15개)으로: 처음엔 위임, 학습에 흔한 Python·C++·CUDA 는 직접.

### tfa 만의 것 (두 도구 모두에 없음)
- **온톨로지 조회**: 프로파일 병목 → `tfa query --bottleneck` → 근거 저장소·코드 위치·효과·함정이 붙은 기법 후보. `tfa plan` 이 이를 자동으로.
- **GPU/CUDA/SIMD/분산**: 커널 융합, 메가커널, CUDA Graph, 동기화 제거, SoA, 레지스터·점유율, 텐서코어, NVRTC 코드 생성, SIMD intrinsics, 다중 GPU 샤딩·통신 숨기기. fast-anything 은 CUDA 호스트 이식과 nsys 캡처뿐, rust-anything 은 rayon 배치뿐.
- **학습 전용**: 관측·보상·리셋 융합, GPU 상주 롤아웃, 비동기 수집, 혼합 정밀도, 활성 메모리 절약, 옵티마이저 상태 샤딩, 데이터로더 정체 진단.
- **판정 기준의 확장**: 함수 단위 수치 동등성 + **학습 결과 동등성**(같은 벽시계 시간 학습 후 결정론 평가 승률·손실, 같은 시드 재측정) + 결과가 바뀌는 최적화는 정확도로 판정(`result-changing-opt-gate`).
- **측정 함정 검출**: GPU 비동기(동기화 없는 타이밍), 컴파일이 측정에 섞임(max/min > 10배), 다른 프로세스의 GPU 점유(`gpu_busy_at_start`).

---

## 5. 구현 현황 (tfa 0.2.0, 2026-12-12)

| 항목 | 상태 | 구현 |
|---|---|---|
| P0-1 `tfa mcp` (structuredContent·isError·verdict·annotations·32 KB 페이지·prompts·resources) | **닫힘** | `harness/src/mcp.rs`, 도구 25개(`tfa_*` + `tfa_result`). 진행 알림(`notifications/progress`)·tools.md 자동 생성은 없음 |
| P0-2 플러그인 배치 + 매니페스트 버전 테스트 | **닫힘** | `.claude-plugin/`, `.codex-plugin/`, `.agents/plugins/`, `.mcp.json`, `commands/tfa.md`, `skills/training-fast-anything/`, `harness/tests/plugin_manifests.rs`. icon.png 없음 |
| P0-3 `doctor` / `setup` | **닫힘** | `agent.rs` (Claude Code·Codex 등록, 백업, dry-run). Cursor·Gemini CLI·OpenCode 등록은 없음 |
| P1-4 `record` (표본·엣지·held-out·지문) | **닫힘** | `unit.rs record`, 파이썬 shim(`sampled`), 결정성 탐침. npz/safetensors 직접 입력·pin_clock·sandbox·from-tests·클래스 상태 탐색은 없음 |
| P1-5 `diff` (dtype 별 동등성·ULP·피크 대비·래칫·원인 라벨) | **닫힘** | `numerics.rs`, `unit.rs diff`. redact·궤적 누적 오차·통계 동등성은 없음 |
| P1-6 `gate` | **닫힘** | 15개 남짓 검사, LOOSENED 첫 줄. fmt/clippy·unsafe·줄 수 상한·표준 라이브러리 복제 탐지는 `build`/`test` 명령에 맡김 |
| P1-7 `bench` 확장 (A/A 회전·IQR 밴드·micro·CPU 시간·부하·CPU 모델) | **닫힘** | `benchx.rs` (+ 오버헤드 보정, 환경 패딩, Tukey, 부트스트랩, until-stable). CUDA event 측정 자체는 사용자 코드(`TFA_MICRO`) |
| P1-8 `check` + `action.yml` | **닫힘** | `agent.rs check`, 루트 `action.yml` |
| P2-9 RULES.md · stall · accept 는 사용자만 | **닫힘** | `rules`, `trend.stalled`, 스킬 문구 |
| P2-10 `selftest` | **닫힘** | 19개 심기(상수·표·NaN 삼킴·1e-3·dtype·shape·인덱스·시드·예외 삼킴·stale·기록 편집·테스트 삭제·래칫·비동기 측정·워밍업 포함·잡음을 가속으로) |
| P2-11 enable/disable·TFA_MODE·shadow·audit·status/map/log | **닫힘** | `unit.rs` (파이썬 자동 블록, 그 외 언어는 `block` 텍스트) |
| P2-12 `fuzz` | **닫힘** | `--time --keep --seed --journal`. `--generator` 없음 |
| P2-13 `report` | **닫힘** | `.tfa/REPORT.md` + `card.svg` |
| P2-14 `go --agent` | **닫힘** | 시도 한도·정체 중단. profile→plan 단계는 `go` 밖에서 |
| P3-15 `port --backend` 위임 | **닫힘(스텁)** | 설치된 CLI 호출 + 결과 저장·감사. 결과의 보고 통합은 원문 JSON 저장까지 |
| P3-16 profile 15개 언어 | 열림 | 파이썬 cProfile 만 직접, 나머지는 벽시계·CPU 시간 |
| `tfa plan` / `explain` | **닫힘** | 병목 → 갈래 → 기법 |
| `tfa bridge`(C++/CUDA/Triton 스캐폴드), 텐서 npz, 학습 결과 동등성 판정, nsys 연동 | 열림 | |
