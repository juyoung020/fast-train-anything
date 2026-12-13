# tfa 하네스 사용서

`tfa` 는 Rust 단일 바이너리다(파이썬 없음). 세 가지 일을 한다.
1. 온톨로지(저장소 기록 → 기법 그래프) 검사·집계·질의·검색·갱신.
2. **네이티브 재구축 흐름**(v0.3, 기본 흐름): 처음 측정 → 하한 → 계약서 → 골격 생성 → 모듈 병렬 작성 → 적대적 검증 → 끝 측정 → 보고. 아래 "네이티브 재구축 명령" 절.
3. 단위(unit) 검증 루프(v0.2부터): 원본 기록 → 후보 대조(dtype 별 수치 동등성) → 완료 게이트 → A/A 벤치 → 가역 교체. 함수 하나를 바꾸는 작은 작업용.

## 빌드·설치·멈추기
```bash
cd harness && cargo build --release          # → harness/target/release/tfa(.exe)
cargo test --release                         # 단위·통합 테스트(selftest, MCP 왕복, 매니페스트 버전)
tfa setup [--dry-run] [--remove]             # Claude Code(claude mcp add --scope user)·Codex(~/.codex/config.toml, 백업 .tfa-backup)에 MCP 등록
```
- 모든 명령은 끝나면 종료한다(상주하는 것은 `tfa mcp` 하나(stdin 이 닫히면 끝)와 `tfa job start` 로 띄운 작업 러너(명령이 끝나면 끝, `tfa job stop` 으로 멈춤)). 멈추기는 Ctrl+C.
- 전역 옵션: `--root <온톨로지 경로>`(기본: 위로 올라가며 `ontology/vocab.yaml` 찾기), `--project <작업 폴더>`(기본: 현재 폴더, `.tfa/` 가 여기 생김), `--json`(기계용 출력).
- 종료 코드: 0 통과/정보, 1 판정 실패(fail), 2 사용 오류.

## 플러그인 배치 (루트 = 플러그인)
`.claude-plugin/{plugin.json, marketplace.json}`, `.codex-plugin/plugin.json`, `.agents/plugins/marketplace.json`, `.mcp.json`(`tfa mcp`, `fta-prof mcp` 두 서버), `commands/tfa.md`(슬래시 `/tfa <학습 명령>`), `skills/training-fast-anything/{SKILL.md, workflow.md, numerics.md, domains/*.md}`, `action.yml`(GitHub Action). 버전은 `harness/Cargo.toml` 과 매니페스트 4개가 같아야 하며 `tests/plugin_manifests.rs` 가 검사한다.

## 온톨로지 명령
| 명령 | 하는 일 | 출력 |
|---|---|---|
| `tfa validate [--strict]` | `ontology/repos/*.yaml` 스키마·어휘 검사, 커버리지 | 오류·경고, 오류 시 1 |
| `tfa build` | 기법 단위 집계 | `ontology/techniques/`, `index.json`, `docs/*.md` |
| `tfa query --bottleneck host-sync` (`--category/--technique/--domain/--text`) | 기법 찾기 | 기법 목록 / 근거 링크 |
| `tfa plan [--bottleneck b ...] [--limit 8]` | 병목 → 큰 갈래(PILLARS.yaml: sim/train/gpu/prepost/base) → 기법 후보. 병목을 안 주면 `.tfa/profile.json` 의 2 % 넘는 핫스팟 추정 병목 사용 | 갈래·기법 목록 |
| `tfa explain <기법 id>` | 4 KB 이하 요약(효과·학습 적용·함정·근거 링크) | JSON |
| `tfa check-evidence` | 근거 경로가 커밋에 있는지 `gh api` 로 확인 | 없는 경로 |
| `tfa onto index [--full]` | 온톨로지 조각(기법·근거·배치)을 EmbeddingGemma 2 로 임베딩, 내용이 바뀐 조각만 다시 | `ontology/search/embeddings.bin` |
| `tfa onto search "<질의>" [--k 5] [--kind technique\|evidence\|card] [--mode auto\|dense\|exact] [--include-inactive] [--per-chunk]` | 정확한 id·경로 일치 → 벡터 검색. 모델·색인이 없으면 정확 일치만 돌려주고 `tfa onto index` 를 안내. 조각은 파일이 바뀔 때만 다시 읽음(임시 폴더 캐시) | 기법당 한 줄(요약·조각·출처) |
| `tfa onto eval <queries.yaml>` | 검색 품질(recall@k, MRR) | 모드별 점수 |
| `tfa onto update <url>[@sha]` / `--refresh <repo>\|all` | 저장소 추가·갱신 한 단계(고정 커밋 → 작업 꾸러미 → 근거 검사·중복 거부 → 빌드·배치·색인 → 게이트, 실패 시 되돌림) | 온톨로지 갱신 |
| `tfa onto place` | 부품이 실제로 품지 않은 `part:` 배치를 칸 등으로 옮김 | `ontology/cards/parts_backlog.yaml` |

## 네이티브 재구축 명령
`tfa go --flow native --project <폴더> [--entry "<학습 명령>"] [--agents claude|stub:<dir>]` 가 아래를 순서대로 부른다. 에이전트는 설계·코드를 한 번 쓰고, 빌드·검증·측정은 하네스가 끝에 한 번 한다(`--max-repairs` 기본 0).

| 명령 | 하는 일 | 출력 |
|---|---|---|
| `tfa baseline --entry "<cmd>"` | 처음 측정 한 번: fta-prof 가 레퍼런스를 기록기 아래에서 한 번 돌림(속도·명세·정답·난수·저정밀·보류 시드·L3 정답) | `.tfa/baseline/`(정답·난수는 safetensors) |
| `tfa sol` | 스텝·환경 스텝당 하한(이 GPU에서 잰 대역폭·연산·그래프 노드·grid sync 지연) | `.tfa/sol.json` |
| `tfa spec ask` / `tfa spec check` | 명세 질문을 spec.yaml 항목으로 / `spec/steps` 프로그램 실행·주장 검사 | |
| `tfa contract check [contract]` / `tfa contract request` | 계약서 버퍼·순서·이벤트·플래그·모듈 소유 검사 / 변경 요청 기록 | |
| `tfa native new` / `tfa native lint` | 계약서에서 `native/` 골격 생성(아레나·SoA·플래그·모듈 크레이트·L1 테스트, 칸 머리에 기법 메뉴·하한) / 레퍼런스·프레임워크 의존 검사 | `native/` |
| `tfa verify` | L1~L3 적대적 검증(출력 센티넬, 문제 크기 고정, 보류 시드, 환경 사이 누수, 저정밀 허용오차) | 판정 |
| `tfa bisect` | 검증 실패 원인 좁히기(FTA_OFF 플래그 이분 / 모듈 오라클 섞기) | |
| `tfa train-eq` | L4 학습 결과 동등성(백그라운드 작업) | |
| `tfa card audit [--prof .tfa/final/prof]` | 끝 측정의 fta-prof 결과 → 모듈별 수리 항목 + 기법 메뉴 | `.tfa/audit.json` |
| `tfa report --native` | 처음 대비 끝 환경 스텝/초, 하한 대비 %, 커널별 표, 검증 상태 | `.tfa/REPORT.md`, `report.json` |
| `tfa eval run\|report` | 참조 과제(`evals/projects/`)로 스킬 평가 | |
| `tfa hook pre-tool-use\|stop` | 플러그인 훅 진입점(`hooks/hooks.json`) | |

## 단위 검증 루프
단위(unit) = 최적화 대상 하나(함수·커널 래퍼·env step…). 파일은 `.tfa/units/<unit>/`.

### 실행 규약 (JSONL)
원본·후보 명령은 stdin 한 줄에 JSON 입력 하나, stdout 한 줄에 JSON 출력 하나. 텐서 `{"$tensor":{"dtype":"f32","shape":[n],"b64":"<리틀엔디안 원시 바이트>"}}`(또는 `"data":[...]`), 특수 실수 `{"$float":"nan|inf|-inf|-0"}`, 예외 `{"$error":"ValueError","message":"..."}`, 튜플 `{"$tuple":[...]}`. JSON 이 아닌 줄은 무시. 중간에 죽으면 그 입력은 dropped, 새 프로세스로 이어감.
파이썬은 `--python-target mod:fn` 을 주면 shim(`.tfa/units/<u>/tfa_shim.py`, numpy·torch·bf16 인코딩)이 이 규약을 대신 말한다. shim 의 `sampled("<unit>", n)` 데코레이터를 실제 학습 실행에 붙이면 실제 입력이 `inputs.jsonl` 에 쌓인다. `micro(kernel_ms=…, sync_ms=…)` 는 `TFA_MICRO` 줄을 찍는다.

| 명령 | 입력 | 출력·부작용 | 주의 |
|---|---|---|---|
| `tfa init <u> --original "<cmd>" --candidate "<cmd>"` 또는 `--python-target m:f --python-candidate m2:f` `[--sources ...] [--candidate-sources ...] [--tests ...] [--build cmd] [--test cmd] [--pillar] [--enable-file f] [--force]` | 명령·파일 목록 | `unit.json`(파이썬이면 shim 복사) | `sources`·`candidate_sources` 가 비면 gate 가 실패한다(조용한 생략 없음) |
| `tfa record <u> [--inputs f] [--count 200] [--no-edges] [--held-out-every 5] [--held-out-fresh 20] [--seed 1]` | `inputs.jsonl` | `cases.jsonl`(보이는 것: 표본+엣지), `heldout/cases.jsonl`(5번째마다 + 새 시드 변형), `fingerprint.json`(원본 소스·케이스·입력 sha256, 테스트·assert 수) | 엣지: NaN, ±inf, -0, denormal, 최대값, 0, 빈 배열, 첫 축 4배 배치, 정수 0/-1/1/i32max. 처음 5개를 다시 돌려 다르면 fail(시드 고정 필요). 원본은 `TFA_MODE=old` 로 실행 |
| `tfa diff <u> [--show 5] [--atol/--rtol/--ulp] [--peak] [--write-known-failures] [--prune-known-failures]` | 보이는 케이스 | 불일치 그룹(원인 라벨·경로·예시·힌트), 통계(max abs/rel/ULP), 래칫, `trend.stalled`, `last_diff.json` | 명령줄 허용오차는 저장되지 않고 LOOSENED 로 표시, gate 는 무시 |
| `tfa tolerance <u> --dtype f32 [--atol] [--rtol] [--ulp] [--peak true] [--allow-large-tolerance]` | | `unit.json` 허용오차 | 사용자 결정. 1e-3 초과는 `--allow-large-tolerance` 필요 |
| `tfa gate <u> [--accept-known-failures] [--accept-missing-baseline]` | | 검사 목록, `gate.json`, 실패 시 1 | 아래 검사 전부. accept 플래그는 사용자만, 첫 줄 LOOSENED 에 표시 |
| `tfa bench --unit <u> [--rounds n] [--budget 60] [--no-steady] [--cv 0.02] [--warmup 1] [--micro]` | `unit.json` 의 `bench{baseline, candidate, metric_prefix?, higher_is_better?, rounds?}` | `bench.json`(후보 버전 sha, `measurement` 포함) | 아래 측정 절. `--rounds`(또는 unit 의 `rounds`)를 주면 그 횟수 고정, 없으면 정상 상태 자동 정지 |
| `tfa bench --baseline "<cmd>" --name n [--budget 60] ... -- <cmd>` | 두 명령 | `bench/<n>-<ts>.json` | 단위 없이 A/A |
| `tfa bench --name n [--warmup 1] [--repeat n] [--budget 60] [--no-steady] [--metric-prefix "SPS="] [--micro] -- <cmd>` | 한 명령 | `bench/<n>-<ts>.json` | `--repeat` 를 주면 고정 횟수, 없으면 자동 정지. CPU 시간·Tukey 이상치·출처 |
| `tfa compare a.json b.json` | bench JSON 둘 | 속도비, 부트스트랩 변화 검정(1 % 잡음 문턱: improved/regressed/no-change/inconclusive), 경고(편차>10 %, max/min>10배, dirty, GPU·명령 다름) | |
| `tfa check [units...] [--no-bench] [--max-slowdown 5]` | | 단위별 pass / output_mismatch / regression / inconclusive, `.tfa/check.json` | CI 용. `action.yml` 이 이것을 부른다 |
| `tfa enable <u> [--force]` | `unit.json` 의 `enable{file, comment?, block? 또는 python_target/python_candidate}` | 파일 끝에 표시 블록 추가, `enable.json`, 원본 백업 | 현재 후보가 gate 통과 + bench 가 slower 아님이어야 함. `--force` 는 사용자만. 실행 중 `TFA_MODE=old` 또는 `TFA_DISABLE_<UNIT>=1` 이면 원본 |
| `tfa disable <u>` | | 블록 제거, 손대지 않았으면 바이트 그대로 복원 | |
| `TFA_MODE=shadow` 로 학습 → `tfa shadow <u> [--inputs f] [--sample 1.0]` | `shadow_inputs.jsonl` | 원본·후보 동시 재생, 불일치를 `shadow.jsonl` 에 | 파이썬 블록이 표본(`TFA_SHADOW_SAMPLE`, 기본 1 %)을 기록 |
| `tfa fuzz <u> [--cases 200] [--seed 1] [--time s] [--keep] [--journal]` | 기록 입력(또는 shadow 저널) | 시드 변형(NaN·inf·denormal 주입) 차분 결과 | `--keep` 은 실패를 케이스로 추가하고 지문 갱신(감사 로그) |
| `tfa status` / `tfa map [--check]` / `tfa log [--unit u] [--n 30]` | | 단위 상태 / `.tfa/MAP.md`(stale 있으면 `--check` 실패) / 감사 로그 꼬리 | |
| `tfa rules [--add "..."]` | | `.tfa/RULES.md` | 사용자 교정만 추가. MCP 프롬프트에 포함 |
| `tfa report` | 저장된 gate·bench | `.tfa/REPORT.md`, `.tfa/card.svg` | 그 실행에서 잰 숫자만 옮김 |
| `tfa job start <이름> [--timeout s] -- <cmd>` / `tfa job status [이름]` / `tfa job stop <이름>` | 긴 명령 | `.tfa/jobs/<이름>/{job.json, status.json, output.log}` | 아래 백그라운드 작업 절 |
| `tfa selftest [--keep]` | | 틀린 최적화 심기 결과, 하나라도 못 잡으면 1 | 임시 폴더에서 내장 `tfa __demo` 서버로 돌아 파이썬 불필요 |
| `tfa go <u> --agent claude\|codex\|"<cmd>" [--attempts 3] [--bench] [--enable]` | 기록된 단위 | `TASK.md` 작성 → 에이전트 실행 → diff → gate → (bench) → (enable) | 시도 한도, 3회 무진전이면 멈추고 질문 |
| `tfa profile -- <cmd>` | 학습 명령 | 파이썬이면 cProfile 자체 시간 순위, 2 % 문턱, 병목 추정, `.tfa/profile.json` | 네이티브·GPU 는 벽시계·CPU 시간만, perf/nsys 결과를 `plan --bottleneck` 에 |
| `tfa doctor` | | cargo·python·numpy·torch·nvcc·nsys·ncu·드라이버·claude·codex·두 위임 도구, GPU 를 쓰는 다른 프로세스, MCP 등록 여부 | nvidia-smi 조회만(CUDA 컨텍스트 안 만듦) |
| `tfa port --backend rust-anything\|fast-anything -- <args>` | | 위임 결과 `.tfa/delegated/*.json`, 감사 로그 | 설치돼 있을 때만. 앱 전체 이식·새 앱·Android·package 는 이 경로 |

### gate 검사
tolerance_policy, recording_present / original_unchanged(원본 소스 sha), recordings_untouched(케이스·held-out sha), sources_listed, build, tests, tests_not_reduced(테스트 함수·assert 수), candidate_sources_listed, no_hardcoded_recordings(기록 출력의 6자리 이상 유효숫자 값이 후보 소스에 3개 이상; `recorded-literal:` 주석 줄 예외), no_original_or_recording_access(원본 파일명·`cases.jsonl`·`.tfa/units` 언급), no_stubs, visible_cases_match(+known-failures 래칫), held_out_match(값은 가림), budget(`unit.json budget{max_slowdown_pct, min_speedup}`, 같은 후보 버전의 bench 만).

### 수치 동등성
`skills/training-fast-anything/numerics.md` 참조. 기본: f64 atol=rtol=1e-12·ULP 4, f32 1e-6·ULP 4, f16/bf16 1e-2·ULP 2, 정수·bool·shape·dtype·문자열 정확, NaN 위치 일치, ±inf 정확, `3` ≠ `3.0`. 원인 라벨: small_float_drift(허용치 100배 이내: FMA·합산 순서·TF32), large_error, nan_swallowed, nan_mismatch, inf_mismatch, sign_flip, dtype, shape, int_mismatch, int_vs_float, missing_error 등.

### 측정
- A/A 회전: 라운드마다 [baseline, baseline(A/A), candidate] 를 `round % 3` 만큼 왼쪽 회전, 사이드별 워밍업. 쌍대 % 변화의 사분위(파이썬 `statistics.quantiles` 방식)가 A/A 사분위 밴드(항상 0 포함) 밖일 때만 faster/slower, 아니면 noise, 3라운드 미만 inconclusive. 지표(`metric_prefix`)가 있으면 지표로 판정.
- 측정 시간 규칙(fta-prof 와 같음):
  - `--budget 60`(초, 기본 60, 예전 이름 `--max-time` 도 받음): 워밍업·오버헤드 보정까지 포함한 벤치 전체의 벽시계 상한. 마감에 아직 도는 실행은 감시 스레드가 프로세스 트리째 죽이고 버린다(A/A 는 그 라운드 전체를 버려 짝을 유지). 시간 측정은 메인 스레드의 `wait()` 라서 감시 때문에 늘지 않는다.
  - 워밍업 버림: `--warmup 1`(A/A 는 사이드마다) 실행은 통계에 넣지 않는다. 워밍업 중 예산이 끝나면 오류(예산을 늘리라는 안내).
  - 정상 상태 자동 정지(횟수를 고정하지 않았을 때): 최근 20회의 CV(표본 표준편차/평균) < 2 %(`--cv`, 예전 이름 `--until-stable`), 또는 100회 이상에서 평균의 95 % 신뢰구간 반폭 ≤ 2 %. A/A 는 세 사이드 모두(지표 판정이면 지표 값 기준) 만족해야 멈춘다. `--no-steady` 는 고정 횟수나 예산까지 돈다. 자동 모드 상한 10,000회.
  - 보고: 결과 JSON 의 `measurement{budget_s, total_s, warmup_s, measure_s, warmup_discarded, stop, ...}` 와 텍스트 끝줄 `measured N runs/rounds in Xs (total Ys of budget Zs ...); stop: <이유>`. 이유는 `steady: CV ...` / `steady: 95% CI half-width ...` / `budget 60s` / `iteration limit N`. 예산에 걸려 20회 미만이면 "not steady" 경고.
  - A/A·IQR 밴드·부트스트랩·Tukey 판정은 그대로다. 자동 모드는 라운드 수가 늘어나므로 같은 판정이 더 단단해진다. `tfa check`·`tfa go --bench` 도 같은 규칙(예산 60 초/단위, unit 의 `rounds` 가 있으면 고정).
- 추가(area_11 조언 반영): 빈 명령 5회로 하네스 오버헤드를 재서 뺌, 매 실행 `TFA_PAD` 환경변수 길이를 무작위로 바꿔 메모리 배치 편향 평균화, Tukey 이상치는 보고만(버리지 않음) + 첫 실행 이상치 경고, 부트스트랩 95 % 신뢰구간(1 % 잡음 문턱).
- `--micro`: 출력의 `TFA_MICRO kernel_ms= launch_ms= sync_ms= h2d_ms= d2h_ms=` 를 실행별 합산해 중앙값. GPU 필드가 있는데 `sync_ms` 가 없으면 "비동기 측정" 경고, 합이 벽시계보다 크면 중복 집계 경고. GPU 쪽 측정(이벤트, N회 enqueue 후 1회 동기화, L2 flush)은 사용자 코드 책임이고 shim `micro()` 로 넘긴다.
- 출처: git rev·dirty, OS·arch, CPU 모델, 논리 스레드, 시작 시 부하(Windows: 250 ms CPU 사용률, Linux: loadavg), GPU 이름·드라이버·클럭·전력·throttle 사유, 시작 시 GPU 사용률, CPU 시간(Windows GetProcessTimes, 유닉스 자식 rusage; 손자 프로세스는 미포함).

## 백그라운드 작업 (L4 · 긴 검사)
L4(같은 샘플 수·같은 벽시계 학습 후 최종 지표 비교)처럼 몇 분~몇 시간 걸리는 검사는 에이전트가 기다리지 않도록 백그라운드 작업으로 돌린다. `tfa train-eq` 가 이 작업 기능 위에서 돈다. 임의의 L4 명령(학습 + 평가 스크립트)도 `l4` 같은 이름으로 직접 띄우고 상태를 조회할 수 있다.
- 시작: `tfa job start l4 [--timeout 86400] -- <L4 명령...>` → 바로 돌아온다(러너 pid, 상태 파일 경로). 러너 `tfa __job-run` 이 분리 프로세스(Windows: 콘솔 창 없음·새 프로세스 그룹·가능하면 호출자 job object 밖, 유닉스: 새 프로세스 그룹)로 명령을 실행한다. 명령은 프로젝트 폴더에서 `TFA_JOB=<이름>` 환경변수와 함께 돈다.
- 조회: `tfa job status l4` → `state`(starting / running / pass / fail / timeout / stopped / lost), 경과 초, 종료 코드, 출력 끝 15줄. 명령이 `tfa --json ...` 이면 마지막 줄 JSON 을 `result` 로 붙이고, 그 `verdict` 가 fail 이면 상태도 fail. 이름 없이 `tfa job status` 는 전체 목록. 종료 코드: pass/info 0, fail·timeout·lost 1.
- 멈추기: `tfa job stop l4` → 프로세스 트리를 죽이고 stopped 로 기록(최대 10 초 대기).
- 파일: `.tfa/jobs/<이름>/job.json`(명령·제한 시간), `status.json`(임시 파일 후 rename 으로 원자적 갱신, 읽는 쪽이 반쯤 쓴 파일을 보지 않음), `output.log`(표준 출력+오류).
- MCP: `tfa_job_start{name, command[], timeout?}`, `tfa_job_status{name?}`(즉시 반환), `tfa_job_stop{name}`. 오래 걸릴 수 있는 도구(`tfa_bench, tfa_check, tfa_go, tfa_fuzz, tfa_profile, tfa_record, tfa_shadow, tfa_selftest`)는 `background: true` 를 받으면 `<도구>-<시각>` 작업으로 띄우고 작업 이름을 돌려준다.
- 주의: 같은 이름이 running 이면 시작을 거부한다(끝난 작업은 덮어씀). PC 재시작 등으로 러너가 사라지면 `lost`. GPU 를 쓰는 L4 와 최종 벤치를 겹쳐 돌리지 않는다(측정 오염) — 최종 벤치가 끝난 뒤 L4 를 시작한다. 작업은 `.tfa/jobs/` 를 지우기 전까지 남는다.

## 모듈 카드
- `tfa card build`(MCP `tfa_card_build`): `ontology/TECHNIQUES.md`·`index.json`·`repos/*.yaml` → `ontology/cards/card_map.yaml` 과 카드 9개(sim obs policy algo runner datapath verify v2 none). 결정적(두 번 돌려도 같은 바이트). 규칙(CAT·KW·OVERRIDE·NONE·WEAKEN)은 `harness/src/cardbuild.rs` 에 있고, 고친 뒤 `cargo build --release` → `tfa card build` → `tfa card coverage`. 자세한 규칙은 `ontology/cards/README.md`.
- `tfa card <module>`: 기본은 아직 적용할 기법만(칸 `slot:`·수리 `repair:`·미배치). `none`/`v2` 로 뺀 기법과 fta-core 부품·생성기·하네스가 이미 품은 기법(`native/fta-core/parts/*.yaml` 의 `embeds`, `part:`/`generator:`/`harness:` 배치)은 개수만 한 줄로. `--all` 은 카드 전체. `v2`·`none` 카드는 항상 전체.
- `tfa card coverage [--placement]` 빠짐 검사(실패 시 1), `tfa card rebuild` 는 모든 id 를 규칙으로 다시 배정.

## MCP 서버
`tfa mcp`(stdio, 줄 단위 JSON-RPC 2.0). 도구 `tfa_doctor, tfa_profile, tfa_plan, tfa_query, tfa_onto_search, tfa_explain, tfa_card, tfa_card_coverage, tfa_card_build, tfa_card_audit, tfa_job_start, tfa_job_status, tfa_job_stop, tfa_init, tfa_record, tfa_diff, tfa_gate, tfa_bench, tfa_compare, tfa_check, tfa_enable, tfa_disable, tfa_shadow, tfa_fuzz, tfa_report, tfa_status, tfa_map, tfa_rules, tfa_log, tfa_selftest, tfa_go, tfa_go_native, tfa_port, tfa_baseline, tfa_sol, tfa_spec_ask, tfa_contract_check, tfa_native_new, tfa_native_lint, tfa_verify, tfa_bisect, tfa_train_eq, tfa_eval, tfa_result`. 측정 도구는 별도 서버 `fta-prof mcp`(`fta_prof_*`). 각 도구는 같은 바이너리를 `--json` 으로 실행해 CLI 와 결과가 같다. 결과는 `structuredContent`(항상 `verdict`), 실패면 `isError: true` + `error`/`fix`. 32 KB 넘으면 `.tfa/results/<id>.json` 에 저장하고 요약 + `delivery.result_id` 를 주며 `tfa_result{result_id, pointer, offset, limit}` 로 페이지 조회. annotations(readOnly/destructive), prompts `speed_up_training`·`port_kernel`(SKILL.md + RULES.md 포함), resources `tfa://skills/training-fast-anything/*`(바이너리에 내장). 공통 인자 `path` = 프로젝트 폴더.

## 주의
- 다른 학습이 GPU 를 쓰는 중이면 `tfa doctor`·`provenance.gpu_busy_at_start` 에 드러난다. 그때의 GPU 수치는 비교에 쓰지 않는다.
- 기록(`cases.jsonl`, `heldout/`, `fingerprint.json`)과 허용오차는 에이전트가 고치지 않는다. 고치면 gate 가 잡는다.
- 단위 루프의 텐서 저장은 JSON+base64 다. 네이티브 흐름의 정답·난수·보류 시드 기록은 safetensors 다.
- `check-evidence` 는 GitHub API 한도를 쓴다(캐시 있음).
