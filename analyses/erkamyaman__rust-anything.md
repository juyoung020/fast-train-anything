# erkamyaman/rust-anything

커밋 `3bccc0f4bd2af69c12e742b23e511aded533cb47` (Cargo.toml 5.3.1, 2026-12-11 push). MIT. 로컬 crates.io 사본 5.1.0 도 대조.

## 개요
앱을 "단위" 하나씩 Rust 로 옮기고, 매 단계 원본을 실제로 돌려 기록한 동작(`cases.jsonl`)과 대조하는 Rust 단일 바이너리 CLI + 같은 이름의 MCP 도구 31개 + Claude/Codex 플러그인 + 스킬. 한 함수 고속화(`go`)부터 앱 전체를 순수 Rust 로 바꾸는 것(`app record → front-door → wire → lift`), 새 CLI 를 스펙부터 만드는 것(`new`, `spec check`)까지 다룬다. TS/JS, Python, C, Go, Ruby, Java, Kotlin, PHP, C#, PowerShell, Swift.

학습 가속과의 관련: **partial**. GPU·학습 전용 기법은 없지만, tfa 가 "검증된 최적화"를 하려면 필요한 하네스 장치(기록-재생 대조, 허용오차 정책, held-out, 반(反)치팅 gate, 측정 분해, 래칫, 감사 로그, 에이전트 규칙 파일)의 기준 구현이다.

## 속도 주장
| 대상 | 수치 | 출처 | 조건 |
|---|---|---|---|
| Fuse.js | 32배(전 코어), 5.3배(1 코어) | README.md | 50,000 문자열, 배치 클래스 |
| Prettier CLI | 3.63 s → 0.20 s, 18배 | README.md | 실파일 59개, 대부분 Node 기동 제거, 파일당 약 7배 |
| Maskito | 호출당 7.6배, 배치 29배 / 일부 함수 0.52배 | README.md | 느려진 함수도 그대로 공개 |

## 기법
1. **기록-재생 대조** (`src/recording.rs`, `src/mismatch.rs`) — 원본을 타입 기반 생성 입력(비ASCII, 이모지, -0, NaN…), `--inputs`, `--from-tests`(원본 테스트 스위트가 부르는 호출), 클래스 상태 탐색(`explore`)으로 돌려 반환·예외·호출 후 인자·stdout 을 기록. 지문(FNV-1a + 파일별 sha256)으로 원본 변경·케이스 편집·누락을 감지해 gate 가 거부. diff 는 불일치를 "서로 다른 차이" 그룹으로 묶고 첫 차이 위치(JSON 경로·문자)와 가능 원인(float rounding, -0 vs 0, key order…)을 붙인다.
2. **부동소수 허용오차 정책** (`src/tolerance.rs`) — `|e−a| ≤ tol·max(|e|,|a|,1)`. 1e-6 초과는 `--allow-large-tolerance` 필요. 정수·문자열·`3` vs `3.0` 은 항상 정확히. 값은 crate 에 저장돼 이후 모든 판정이 같은 값을 쓰고 판정문 `comparison` 에 표시.
3. **held-out** (`src/gate.rs`) — gate 가 새 시드의 신선 입력, 기록 입력 1곳 변형, 클래스 재탐색으로 본 적 없는 케이스를 대조.
4. **반치팅 gate** (`src/gate.rs`, `src/stdlib_copies.rs`) — fmt, clippy `-D warnings`, cargo test, `unsafe` 는 SAFETY 주석만, `unimplemented!` 금지, 기록값 하드코딩 금지(`// recorded-literal: <이유>` 예외만), 원본·타 프로그램 실행·기록 읽기 금지, 마지막 통과 대비 테스트/assert 감소 금지, 오류 반환 함수의 unwrap/panic 금지, 원본 줄 수 3배+50 상한, 손으로 쓴 표준 라이브러리 복제 탐지. 실패 시 MCP `isError: true` + `verdict: "fail"` + 항목별 `fix`.
5. **selftest = 검사기 검사** (`src/selftest.rs` `PLANTS` 17종) — no-op, 항상 예외, 잘못된 예외 타입, 기록값 표, 프로세스 종료, 원본 셸 호출, cases.jsonl include, 추가 출력 등을 심어 각 검사가 실제로 거부하는지.
6. **bench 분해** (`src/bench.rs`, `src/harness.rs`) — 함수별 원본 ns / 이식본(횡단 포함) / 이식본 단독 `port_ns` / 횡단 `crossing_ns`. `min_ms`(200) 동안 반복. load average 로 바쁜 기계 경고, Node 버전 대조, `--counts` 할당 수, `--instructions` callgrind. 판정: ship / 느린 함수는 원본 유지 / 이식 가속 / 더 큰 단위로.
7. **성능 예산** (`src/gate_settings.rs`) — `{"budgets": {"fn": {"max_times_original": 1.0, "max_ms": 0.05}, "*": …}}` 을 같은 이식 버전의 마지막 bench 로 검사.
8. **배치 클래스** (`src/codegen_batch.rs`) — 항목을 한 번 넘겨 Rust 에 보관, `run`/`rank` 가 rayon `par_iter`. 경계 횡단 1회 + 전 코어.
9. **래칫·감사** — `known-failures.txt`(통과하기 시작하면 gate 실패), `known-diffs.jsonl`(의도된 차이, 사라지면 실패), `rust/audit.jsonl`(enable/disable/wire/lift/gate 기록, 버전·커밋), `map`(원본이 바뀐 이식 `changed_upstream`).
10. **에이전트 정직성** — `rust/RULES.md`(사용자 교정 누적, 모든 프롬프트에 포함), `trend.stalled`(3회 변경 무진전 → 멈추고 질문), "Never loosen a verdict", "Review before done(다른 모델/새 에이전트 리뷰)", 다중 에이전트 claim, `accept_*` 플래그는 사용자만.

## 검증·측정
CI: fmt/clippy/test, 데모 이식 전부 gate, Windows·PowerShell 잡. `action.yml` 로 사용자 저장소에서 push 마다 gate. `docs/tools.md` 는 MCP 도구 목록에서 테스트(`tests/tools.rs`)로 생성. evals(go/py/ts textkit + heldout) 와 `scripts/skill-eval`.

## 반면교사
- 이식+버그 수정을 한 변경에 섞기 → 회귀와 구분 불가.
- 테스트 0개 통과를 증명으로 착각.
- 작은 함수 단독 이식 → FFI 횡단이 더 비쌈.

## 출처
- https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/skills/rust-anything/SKILL.md
- https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/docs/tools.md
- https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/gate.rs
- https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/tolerance.rs
- https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/bench.rs
- https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/selftest.rs
- https://github.com/erkamyaman/rust-anything/blob/3bccc0f4bd2af69c12e742b23e511aded533cb47/src/gate_settings.rs
