# tfa 하네스 사용서

`tfa` 는 Rust 단일 바이너리다(파이썬 없음). 두 가지 일을 한다.
1. **네이티브 재구축 흐름**: 처음 측정 → 하한 → 계약서 → 골격 생성 → 모듈 병렬 작성 → 적대적 검증 → 끝 측정 → 판정 → 보고. 아래 "네이티브 재구축 명령" 절.
2. 온톨로지(저장소 기록 → 기법 그래프) 검사·집계·검색·갱신.

## 빌드·설치·멈추기
```bash
cd harness && cargo build --release          # → harness/target/release/tfa(.exe)
cargo test --release                         # 단위·통합 테스트(selftest, MCP 왕복, 매니페스트 버전)
tfa setup [--dry-run] [--remove]             # Claude Code(claude mcp add --scope user)·Codex(~/.codex/config.toml, 백업 .tfa-backup)에 MCP 등록
```
- 모든 명령은 끝나면 종료한다(상주하는 것은 `tfa mcp` 하나(stdin 이 닫히면 끝)와 `background: true` 로 띄운 작업 러너(명령이 끝나면 끝)). 멈추기는 Ctrl+C.
- 전역 옵션: `--root <온톨로지 경로>`(기본: 위로 올라가며 `ontology/vocab.yaml` 찾기), `--project <작업 폴더>`(기본: 현재 폴더, `.tfa/` 가 여기 생김), `--json`(기계용 출력).
- 종료 코드: 0 통과/정보, 1 판정 실패(fail), 2 사용 오류.

## 플러그인 배치 (루트 = 플러그인)
`.claude-plugin/{plugin.json, marketplace.json}`, `.codex-plugin/plugin.json`, `.agents/plugins/marketplace.json`, `.mcp.json`(`tfa mcp` 서버 하나), `commands/tfa.md`(슬래시 `/tfa <학습 명령>`), `skills/training-fast-anything/{SKILL.md, workflow.md, numerics.md, domains/*.md}`. 버전은 `harness/Cargo.toml` 과 매니페스트 4개가 같아야 하며 `tests/plugin_manifests.rs` 가 검사한다.

## 온톨로지 명령
| 명령 | 하는 일 | 출력 |
|---|---|---|
| `tfa explain <기법 id>` | 4 KB 이하 요약(효과·학습 적용·함정·근거 링크) | JSON |
| `tfa onto index [--full]` | 온톨로지 조각(기법·근거·배치)을 EmbeddingGemma 2 로 임베딩, 내용이 바뀐 조각만 다시 | `ontology/search/embeddings.bin` |
| `tfa onto search "<질의>" [--k 5] [--kind technique\|evidence\|card] [--mode auto\|dense\|exact] [--include-inactive] [--per-chunk]` | 정확한 id·경로 일치 → 벡터 검색. 모델·색인이 없으면 정확 일치만 돌려주고 `tfa onto index` 를 안내. 조각은 파일이 바뀔 때만 다시 읽음(임시 폴더 캐시) | 기법당 한 줄(요약·조각·출처) |
| `tfa onto eval <queries.yaml>` | 검색 품질(recall@k, MRR) | 모드별 점수 |
| `tfa onto update <url>[@sha]` / `--refresh <repo>\|all` | 저장소 추가·갱신 한 단계(고정 커밋 → 작업 꾸러미 → 근거 검사·중복 거부 → 빌드·배치·색인 → 게이트, 실패 시 되돌림) | 온톨로지 갱신 |

## 네이티브 재구축 명령
`tfa go --project <폴더> [--entry "<학습 명령>"] [--agents claude|stub:<dir>]` 가 아래를 순서대로 부른다. 에이전트는 설계·코드를 한 번 쓰고, 빌드·검증·측정은 하네스가 끝에 한 번 한다(`--max-repairs` 기본 0).

| 명령 | 하는 일 | 출력 |
|---|---|---|
| `tfa baseline --entry "<cmd>"` | 처음 측정 한 번: fta-prof 가 레퍼런스를 기록기 아래에서 한 번 돌림(속도·명세·정답·난수·저정밀·보류 시드·L3 정답) | `.tfa/baseline/`(정답·난수는 safetensors) |
| `tfa sol` | 스텝·환경 스텝당 하한(이 GPU에서 잰 대역폭·연산·그래프 노드·grid sync 지연) | `.tfa/sol.json` |
| `tfa doctor [--fix]` | 도구·CUDA·드라이버·GPU 카운터 권한·TdrDelay·fta-prof·임베딩 모델·MCP 등록·GPU 를 쓰는 다른 프로세스 점검, 실패마다 고치는 법 | 판정 |
| `tfa bootstrap` | 첫 사용: SPEC.md, spec/steps, 프로젝트 용어집, 주석 금지 lint(멱등) | |
| `tfa spec ask` / `tfa spec check` | 명세 질문을 spec.yaml 항목으로 / `spec/steps` 프로그램 실행·주장 검사 | |
| `tfa contract check [contract]` / `tfa contract request` | 계약서 버퍼·순서·이벤트·플래그·모듈 소유 검사 / 변경 요청 기록 | |
| `tfa glossary check [contract]` | 계약서·SPEC.md·spec.d 에서 피할 말 찾기 | |
| `tfa native new` / `tfa native lint` / `tfa native resources` | 계약서에서 `native/` 골격 생성(아레나·SoA·플래그·모듈 크레이트·L1 테스트, 칸 머리에 기법 메뉴·하한) / 레퍼런스·프레임워크 의존 검사 / `nvcc -Xptxas -v` 로 커널별 레지스터·스필·공유 메모리 | `native/`, `.tfa/lint.json`, `.tfa/native/resources.json` |
| `tfa verify` | L1~L3 적대적 검증(출력 센티넬, 문제 크기 고정, 보류 시드, 환경 사이 누수, 저정밀 허용오차). 실패하면 `next:` 로 `tfa bisect` 를 안내 | 판정 |
| `tfa bisect` | 검증 실패 원인 좁히기(FTA_OFF 플래그 이분 / 모듈 오라클 섞기) | |
| `tfa train-eq` | L4 학습 결과 동등성(백그라운드 작업) | |
| `tfa card audit [--prof .tfa/final/prof]` | 끝 측정의 fta-prof 결과 → 모듈별 수리 항목 + 기법 메뉴 | `.tfa/audit.json` |
| `tfa judge [--gap .tfa/gap.json] [--dry-run]` | 끝 측정으로 다음 행동 결정(멈춤·재설계·수리·설계자에게 되돌림·비용 모델 고침·진단). 결정마다 `next:` 안내(진단 → `fta-prof run --mode deep`, `fta-prof check`) | `.tfa/judge.json`, `.tfa/candidates.jsonl` |
| `tfa report` | 처음 대비 끝 환경 스텝/초, 하한 대비 %, 커널별 표, 검증 상태 | `.tfa/REPORT.md`, `report.json`, `.tfa/final/report.html` (외부 파일 없는 한 페이지: 속도, `fta-prof diff` 커널 비교, 끝 측정 flame graph, 예상 이득 붙은 finding, 라운드별 judge 결정, 에이전트별 코드 diff; `--open`이면 브라우저로 연다) |
| `tfa eval report` / `tfa eval run` | `.tfa/tool_usage.jsonl` 과 평가 결과의 도구 사용을 도구별로 합산(호출 수·ms·출력 바이트·결정 변경 수) / 참조 과제(`evals/projects/`)로 스킬 평가 | `tool_ledger.json` |
| `tfa selftest [--keep]` | 틀린 계약서·의존·판정·도구 목록을 심고 검사기가 잡는지 확인, 하나라도 못 잡으면 1 | |
| `tfa job status` | `background: true` 로 띄운 작업의 상태 | `.tfa/jobs/<이름>/` |
| `tfa hook pre-tool-use\|stop` | 플러그인 훅 진입점(`hooks/hooks.json`) | |

## 백그라운드 작업 (L4 · 긴 검사)
L4(같은 샘플 수·같은 벽시계 학습 후 최종 지표 비교)처럼 몇 분~몇 시간 걸리는 검사는 에이전트가 기다리지 않도록 백그라운드 작업으로 돌린다. `tfa train-eq` 가 이 작업 기능 위에서 돈다. 임의의 L4 명령(학습 + 평가 스크립트)도 `l4` 같은 이름으로 직접 띄우고 상태를 조회할 수 있다.
- 시작: MCP 도구에 `background: true`(또는 `tfa train-eq --background`) → 바로 돌아온다(러너 pid, 상태 파일 경로). 러너 `tfa __job-run` 이 분리 프로세스(Windows: 콘솔 창 없음·새 프로세스 그룹·가능하면 호출자 job object 밖, 유닉스: 새 프로세스 그룹)로 명령을 실행한다. 명령은 프로젝트 폴더에서 `TFA_JOB=<이름>` 환경변수와 함께 돈다.
- 조회: `tfa job status l4` → `state`(starting / running / pass / fail / timeout / stopped / lost), 경과 초, 종료 코드, 출력 끝 15줄. 명령이 `tfa --json ...` 이면 마지막 줄 JSON 을 `result` 로 붙이고, 그 `verdict` 가 fail 이면 상태도 fail. 이름 없이 `tfa job status` 는 전체 목록. 종료 코드: pass/info 0, fail·timeout·lost 1.
- 파일: `.tfa/jobs/<이름>/job.json`(명령·제한 시간), `status.json`(임시 파일 후 rename 으로 원자적 갱신, 읽는 쪽이 반쯤 쓴 파일을 보지 않음), `output.log`(표준 출력+오류).
- MCP: `tfa_job_status{name?}`(즉시 반환). 오래 걸릴 수 있는 도구(`tfa_go, tfa_verify`)는 `background: true` 를 받으면 `<도구>-<시각>` 작업으로 띄우고 작업 이름을 돌려준다.
- 주의: 같은 이름이 running 이면 시작을 거부한다(끝난 작업은 덮어씀). PC 재시작 등으로 러너가 사라지면 `lost`. GPU 를 쓰는 L4 와 최종 벤치를 겹쳐 돌리지 않는다(측정 오염) — 최종 벤치가 끝난 뒤 L4 를 시작한다. 작업은 `.tfa/jobs/` 를 지우기 전까지 남는다.

## 모듈 카드
- `tfa card build`: `ontology/TECHNIQUES.md`·`index.json`·`repos/*.yaml` → `ontology/cards/card_map.yaml` 과 카드 9개(sim obs policy algo runner datapath verify v2 none). 결정적(두 번 돌려도 같은 바이트). 규칙(CAT·KW·OVERRIDE·NONE·WEAKEN)은 `harness/src/cardbuild.rs` 에 있고, 고친 뒤 `cargo build --release` → `tfa card build` → `tfa onto update`(커버리지 검사 포함). 자세한 규칙은 `ontology/cards/README.md`.



## 도구 목록과 사용 기록
- `harness/tool_registry.yaml` 이 `tfa` 명령과 `fta-prof` MCP 도구 전부의 목록이다: `tool`, `cli`, `tier`(core | on_demand | cli_only), `roles`, `when_to_use`("Use when" 으로 시작, 먼저 해 볼 싼 도구를 적음), `upstream_trigger`, `desc`. MCP 도구 설명은 여기서 나온다. `tfa selftest` 와 `cargo test` 가 목록과 MCP 표가 맞는지, 역할마다 core 가 10개 이하인지 검사한다.
- core 는 `tfa mcp --role <역할>` 이 보여 준다(역할 planner·worker·repair). flow 는 `tfa go` 가 스스로 부른다(역할 없음). cli_only 는 FTA 배포용이다(역할 없음).
- 사용 기록: `.tfa/` 가 있는 프로젝트에서 MCP 호출과 CLI 실행마다 `.tfa/tool_usage.jsonl` 에 한 줄 `{ts, role, tool, tier, ms, out_bytes, trigger, cand_id, unique_kill, decision_changed}` 를 붙인다. `role` 은 MCP 역할 또는 `TFA_ROLE`(기본 cli), `trigger` 는 MCP 인자 `trigger` 또는 `TFA_TRIGGER`, `cand_id` 는 인자·`TFA_CAND_ID`·`.tfa/candidates.jsonl` 마지막 id. `tfa eval report` 가 도구별로 합산한다.

## MCP 서버
`tfa mcp [--role planner|worker|repair]`(stdio, 줄 단위 JSON-RPC 2.0, 기본 역할 planner). 도구 목록은 `harness/tool_registry.yaml` 에서 그 역할의 core 도구(10개 이하, `tfa_result` 포함)다. planner: `tfa_go, tfa_sol, tfa_onto_search, tfa_contract_check, tfa_verify, tfa_spec_check, tfa_glossary_check, tfa_explain, tfa_job_status`. worker: `tfa_spec_ask, tfa_contract_request`. repair: `tfa_onto_search, tfa_verify, tfa_contract_request, tfa_kbench`. fta-prof 는 MCP 서버가 없고 흐름이 직접 부른다. 각 도구는 같은 바이너리를 `--json` 으로 실행해 CLI 와 결과가 같다. 결과는 `structuredContent`(항상 `verdict`), 실패면 `isError: true` + `error`/`fix`. 32 KB 넘으면 `.tfa/results/<id>.json` 에 저장하고 요약 + `delivery.result_id` 를 주며 `tfa_result{result_id, pointer, offset, limit}` 로 페이지 조회. annotations(readOnly/destructive), prompt `speed_up_training`(SKILL.md 포함), resources `tfa://skills/training-fast-anything/*`(바이너리에 내장). 공통 인자 `path` = 프로젝트 폴더, `trigger` = 이 호출을 부른 앞 판정.

## 주의
- 다른 학습이 GPU 를 쓰는 중이면 `tfa doctor` 에 드러난다. 그때의 GPU 수치는 비교에 쓰지 않는다.
- 정답 기록(`.tfa/baseline/`)과 허용오차는 에이전트가 고치지 않는다. 훅이 막는다.
- 네이티브 흐름의 정답·난수·보류 시드 기록은 safetensors 다.
