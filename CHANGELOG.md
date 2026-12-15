# Changelog

이 프로젝트의 주요 변경 사항을 모두 이 파일에 기록한다.

형식은 [Keep a Changelog 1.1.0](https://keepachangelog.com/ko/1.1.0/)을 따르고, 버전은 [Semantic Versioning 2.0.0](https://semver.org/lang/ko/)을 따른다.

## [Unreleased]

## [0.13.0] - 2026-12-16

### Changed
- 이미 네이티브인 원본(Rust·C++·CUDA, 빌드 방식 무관)은 새로 짓지 않고 그 자리에서 고침: `tfa go --entry "<명령>"`이 원본을 git 브랜치 `tfa`에 두고, 루트 빌드 파일(Cargo.toml·CMakeLists.txt·Makefile)로 빌드하고, 실행 3번 중 가장 빠른 시간을 재고, 원본 출력(또는 `--external-oracle` 검사)을 정답으로 기록한 뒤 같은 측정 → 판정 → 수리 → 되돌리기 루프를 모듈 `program` 하나로 돌림. 설계 단계(계획·생성·채우기)는 건너뜀
- `tfa go` 흐름의 프로그램 위치·브랜치·빌드·실행·검사를 `.tfa/baseline/program.json` 하나로 묶음(`native/`·`main`·`cargo build --release`·`--fta-final`이 박혀 있던 곳들)
- 진입 명령이 `target/release/<이름>`이면 그 바이너리만 빌드(`cargo build --release --bin <이름>`), 진입 명령의 상대 경로는 프로젝트 폴더 기준
- `fta-final` 스텝 줄을 찍지 않는 프로그램은 실행 한 번을 스텝 하나로 잼
- `tfa go --external-oracle` 추가(시작 측정으로 넘김)

### Removed
- C++ 원본 기록기(`native_rec`, CMake·GCC·DWARF 함수 훅, 약 1,500줄)와 `gimli`·`object` 의존성: 네이티브 원본은 이제 기록해서 새로 짓지 않고 그 자리에서 고침

### Fixed
- 이미 네이티브인 원본에서 `tfa go`가 개선 루프에 들어가지 못하고 "새로 짓기만 된다"로 멈춤
- `fta-prof flame`·report가 기호 없는 실행 파일에서 주소만 보여 줌: 실행 중 표본의 20 % 이상이 기호 없는 코드면 디버그 정보를 켜는 빌드 방법을 같이 알려 줌
- 작업 트리가 아직 없는 모듈을 병합하려다 충돌로 잡던 것

## [0.12.25] - 2026-12-15

### Changed
- deep pass의 PC 샘플링은 표본 100,000개가 모이면 바로 끝내고 SASS 지표로 넘어감: 짧은 측정 대상(cartpole10 0.3 s)도 끝나기 전에 SASS 실행 횟수까지 받음(핫 PC 32개 모두 SASS·소스 줄, 측정 완료)
- 기법 카드 묶음은 모듈 목록(`native_cli::MODULES`) 하나에 `v2`·`none`을 붙여 만듦(같은 목록이 두 곳에 있던 것)

### Removed
- 저장소 코드·설정·평가 프로젝트·테스트 fixture의 주석 전부(68 파일), 생성기가 붙이던 머리 주석(`card_map.yaml`·`parts_backlog.yaml`·`standard_terms.txt`·생성 Cargo.toml), 배치 파일 머리 주석을 보존하던 코드
- 쓰지 않는 `dropped_samples`, 새니타이저의 쓰지 않는 구조체·필드

### Fixed
- deep pass PC 표본 수가 0으로 나옴: CUPTI 합계 칸 대신 모은 PC별 표본을 더함(cartpole10 0 → 3,337,814)
- PC 샘플링 시간이 결과를 쓴 시각까지로 잡힘: 샘플링을 끈 시각까지로

## [0.12.24] - 2026-12-15

### Changed
- 코드 생성기가 계약 헤더·실행 래퍼·L1 테스트·실행 표에 주석을 써 넣고 파일에 쓸 때 다시 지우던 것을 생성 단계에서 바로 뺌(생성 결과는 빈 줄 말고 같음, 슬롯 파일 주석은 SPEC.md 커널 슬롯 절로 계속 감)

### Removed
- 아무도 읽지 않던 검증 결과 필드(`CaseResult.vars`)와 그 `#[allow(dead_code)]`, 만들고 버리던 값 두 곳

## [0.12.23] - 2026-12-15

### Changed
- 측정은 다른 프로그램을 기다리지 않음: 회차의 스텝은 평범한 빌드 세 번 중 가장 빠른 값(끼어들기는 시간을 늘리기만 함), 세 번이 10 % 넘게 어긋나면 회차 결과 줄에 적기만 함
- 끝 측정·회차 판단 코드를 한 경로로 정리(측정 문맥은 스텝 수치 `measured_context`와 커널 수치 `kernel_context`로 나눔, 숫자 표시 규칙 하나)

### Removed
- 0.12.22의 GPU 빔 대기(최대 `FTA_GPU_IDLE_WAIT_S` 600 s)와 회차 통째 다시 재기: 다른 프로그램이 GPU를 계속 쓰면 루프가 기다리기만 하다 회차를 못 끝냄(cartpole9 r22)

### Fixed
- L1 env 바꿔치기 케이스(`~env<e>`)가 env 축이 없는 배치 전체 결과(합친 기울기·Adam 상태)까지 원래 값과 비교해 올바른 커널도 영원히 실패시키던 것: env 축이 있는 버퍼만 비교(cartpole10 첫 설계가 수리 5번 막힘 → 고친 뒤 L1 통과)

## [0.12.22] - 2026-12-15

### Changed
- kbench 대표값은 케이스마다 중앙값을 낸 뒤 그 평균(`case_median_us`도 기록); GPU가 비었을 때 같은 빌드 세 번이 0.05 µs 안에서 일치
- 수리 항목의 기법은 id 대신 요점(이름·쓰임·주의점·출처 코드 링크, 항목당 3개)으로 들어감: 수리 에이전트가 id만 받고 찾아보지 않던 것(4세션 explain 0회)
- 훅이 같은 실패로 멈춤을 여러 번 막은 뒤 남기는 `.tfa/stuck/<module>.json`을 다음 수리 항목 맨 앞에 넣고 지움(이전엔 아무도 안 읽음)
- `domains/kernels.md`를 수리 지시에 넣음(이전엔 어느 프롬프트에도 안 들어감); 없는 용어(`small_float_drift`)와 옛 절 이름을 고침
- 수리 지시에 `numerics.md`(검증 허용치는 기록된 퍼짐에서 나오고 손으로 정하지 않음)를 넣음
- 수리 프롬프트에 같은 커널 수치(ptxas·구간 시간·스필)가 세 번 들어가던 것을 수리 항목 한 곳으로 줄임(측정 문맥은 스텝 수치 `measured_context`와 커널 수치 `kernel_context`로 나눔)
- 끝 측정의 다시 재기(GPU 바쁨·빌드 세 번 어긋남)를 `measure_steady` 한 곳에서 판단
- 에이전트는 MCP 서버 없이 프롬프트의 `tfa` 명령으로 일함(4세션 MCP 호출 0회); `tfa mcp`는 플러그인 사용자용으로 남김
- `workflow.md`의 MCP 칸이 없는 도구 8개를 가리키던 것을 "CLI only"로 고치고, 수리·작업자 지시에서 계약 변경 요청 안내를 뺌(계약은 첫 계획 뒤 고정)

### Removed
- 보정(calibration) 기능 전체(`calib.rs`, 예측 보정 줄, 보고서 칸): 어느 결정도 읽지 않음
- 판정 규칙 (c)·`ReturnToPlanner`·`next` 제안: 고원 규칙이 먼저 끝내서 닿지 않음
- 작업자·수리 MCP의 `tfa_contract_request`(사람용 CLI로만 남김), 쓰이지 않던 `agents/judge.md`, `domains/llm.md`
- 안 불리는 코드: `glossary_slice`·`run_learn`과 그 사전 점검 2개, `run_batch`·`unit_dir`·`write_jsonl`·`root_from`, 계획 함수의 안 쓰는 인자와 분기
- 아무도 안 읽는 기록: `expected_gain_us`, 판정 후보의 `id`·`parent`, `judge.json`의 `peak_live_bytes`·`idle_gaps` 사본, 도구 사용 기록의 늘 비던 `cand_id`·`unique_kill`·`decision_changed`, 안 읽는 환경 변수 `TFA_JOB`·`FTA_SPEC_STEP`

### Fixed
- 다른 프로그램이 GPU를 쓰는 중에 재서 끝 측정·kbench가 흔들리던 것(989 µs 튐, kbench 165~168 µs 계단): GPU 잠금 뒤 사용률이 10 % 이하로 3번 연속 나올 때까지 기다리고(최대 `FTA_GPU_IDLE_WAIT_S`, 기본 600 s), 끝까지 바쁘면 그 회차를 한 번 다시 재고 회차 기록에 남김
- 끝 측정의 평범한 빌드 세 번이 10 % 넘게 어긋나면 그 회차를 한 번 다시 잼(GPU 바쁨과 같은 처리)
- 오래된 GPU 잠금 회수 사전 점검이 GPU 빔 대기에 걸려 다른 프로그램이 GPU를 쓸 때 실패하던 것: 잠금 회수만 시험
- fta-prof 구간 표가 커널 기록 밖 구간 이벤트까지 이웃 실행에 몰아 담아 합이 476 %까지 나오던 것: 그 커널 기록 안의 이벤트만 세고 겹친 워프 시간은 한 번만 셈(r8 합 91 %)
- 끝 L4(학습 동등성)가 백그라운드로 돌아 보고서보다 늦게 끝나던 것: 보고서 전에 끝까지 돌림
- 수리 지시가 없는 `.tfa/bisect.json`을 가리키던 것: 파일이 있을 때만 적음

## [0.12.21] - 2026-12-15

### Fixed
- 결정성 검사가 계측(`FTA_REGIONS`) 빌드 출력과 일반 빌드 출력을 비교해, 결정적인 빌드를 "비결정"으로 떨어뜨리던 것: 두 실행 모두 같은 일반 빌드
- 수리 에이전트가 SPEC.md `## Rounds`에 하네스와 다른 회차 번호를 쓰던 것: 수리 항목에 측정될 회차 번호를 줌

## [0.12.20] - 2026-12-15

### Fixed
- 판정이 최고 회차의 옛 측정(분석 고치기 전)을 계속 판정하던 것: 판정 전에 최고 회차의 저장된 측정을 지금 분석으로 다시 풀어 씀
- "스텝 전체 조사" 판정이 나오면 슬롯의 감사·격차 항목과 커널별 정밀 진단(레지스터·깊은 측정·멈춤 원인)이 통째로 빠지던 것
- 경쟁·NaN 검사가 앱이 비정상 종료(CUDA 오류 등)해도 "깨끗함"으로 보고되던 것: 종료 코드·미검사 실행·앱 로그를 항목에 넣고, fta-prof check 판정은 `incomplete`
- "다시 재라" 판정이 그냥 수리 회차로 넘어가던 것: 같은 빌드를 다시 잼
- 단계 코드가 `tfa`를 PATH에서 못 찾아 출력 없이 실패하던 것: spec check가 자기 위치를 PATH에 넣음, 실패 출력은 깨진 글자도 보이게

### Changed
- 더 빠른 회차도 같은 시드로 두 번 돌려 출력이 같아야 최고 기록이 됨(결정성), 다르면 되돌리고 차이를 다음 수리에
- 수리 항목에 감사 항목의 온톨로지 기법 id를 붙임
- 회차마다 수리 에이전트의 kbench 결과를 `rounds/r<n>/kbench_<module>.json`으로 보관

## [0.12.19] - 2026-12-15

### Changed
- 사용자 SPEC.md의 주장·단계 코드(spec/steps) 되살림: 주장은 단계 코드로 증명, 수리 에이전트의 `## Rounds` 속도 결과도 kbench로 다시 재는 단계로 적음
- 수리 에이전트가 끝내려 할 때 Stop 훅이 `tfa spec check`를 돌려 단계가 실패하면 못 끝냄, 매 회차 측정 뒤 하네스도 돌려 실패를 다음 수리 항목에 넣음
- 플래너·수리에 `tfa_spec_check` 도구 다시 엶

### Fixed
- native_new 테스트가 실행마다 598 MB 임시 폴더를 남기던 것(공유 폴더 하나를 재사용)
- `## Rounds`는 회차 기록이라 spec check의 "지금 상태만" 규칙(과거형 단어 금지)에서 뺌

## [0.12.18] - 2026-12-15

### Added
- 설계 기록(SPEC.md)에 `## Rounds`: 수리 에이전트가 회차마다 바꾼 것·시도하고 버린 것(kbench 시간 포함)을 적고, 하네스가 측정 결과(µs, 유지/되돌림)를 붙임; 다음 수리 지시문에 이 절을 넣어 되돌린 방향을 다시 고르지 않게

### Fixed
- 스텝 표시가 없는 그래프 앱에서 스텝을 못 찾아 실행 전체를 한 스텝으로 보던 것: 같은 그래프의 반복 실행으로 스텝을 나눔, "GPU 99.9% 놀고 있음" 오판정 없앰

## [0.12.17] - 2026-12-14

### Added
- 수리 에이전트가 자기 작업 사본의 레지스터·넘침·스택·공유 메모리를 직접 봄(`tfa native resources --dir`, MCP `tfa_native_resources`), 수리 지시문에 명령 포함

### Changed
- 플래너 도구에서 `tfa_spec_check` 뺌(사용자 프로젝트엔 spec/steps가 없음, FTA 자체 검사용으로만 남김)

### Fixed
- 측정 기록 유실: 측정 중 50 ms마다·종료 때 강제 플러시, 커널 기록이 0이 되던 회차 없앰
- 커널 시간이 하나도 안 잡힌 회차에서 판정이 "고칠 틈 없음"으로 멈추던 것 — 이제 kbench로 재고 줄이라는 수리로 넘김
- 판정이 수리를 시켰는데 모듈 항목이 비면 수리가 건너뛰어지던 것

## [0.12.16] - 2026-12-14

### Changed
- 루프는 개선이 멈출 때까지: 3회차 연속 새 최고 기록(2% 이상 빠름)이 없거나 판정이 stop일 때 끝남, 고정 6회 기본값 제거(`--speed-repairs N`은 상한으로만), 끝난 이유를 `loop_end` 이벤트로 남김

## [0.12.15] - 2026-12-14

### Changed
- README를 지금 흐름(110배 첫 설계, 루프만, 설계 기록, 시간 지도·kbench)과 지금 하는 일로 갱신; 판정의 재설계·플래너 판정 다음 단계 안내는 kbench로
- 사용자 프로젝트의 SPEC.md는 사람이 읽는 설계 기록(용어집, 설계: 커널마다 무엇을 왜)만: 주장·검사 스크립트(spec/steps)·`tfa spec check` 관문을 첫 설계 흐름에서 뺌, 새 프로젝트에 spec/steps를 만들지 않음. 용어 Living spec → Design record
- 첫 설계는 한 번만, 그 뒤는 루프만: 루프 안의 재설계 경로(판정의 replan·return_to_planner, 구조 감사 항목, 주인 모듈 못 찾은 빌드·검증 실패, 수리 에이전트의 재설계 요청 파일)를 모두 지우고, 그 내용은 모든 슬롯 수리에 "전체 스텝 소견"으로 넘김
- 빌드·검증·끝 측정이 수리 예산 뒤에도 실패하면 실행을 끝내지 않고 최고 기록 빌드로 되돌린 뒤 이유를 다음 수리에 넘김; 실패 판정은 검증·측정된 빌드가 하나도 없을 때만
- 이미 생성된 프로젝트는 계약 검사가 실패해도 재설계하지 않고 루프로 들어감

### Removed
- 재설계가 없어져 쓰이지 않게 된 코드: 모듈 시그니처 비교, 강제 재생성 인자, 작업자 재배정 사유
- 지금 구조와 맞지 않는 변경 요청 CR-13(스펙 관리자)·CR-14·CR-15·CR-19와 다른 CR 안의 재설계·주장 step 문구
- 추적이 커널 기록을 놓친 측정을 실패로 처리하던 검사와 다시 재기(최고 기록을 추적 분석보다 먼저 잡으므로 불필요), 같은 검증 실패 반복 시 종료
- 재설계 전용 preflight 케이스 3개와 픽스처

### Fixed
- CPU가 CUDA 드라이버 안에서 GPU를 기다리는 정상 대기를 fta-prof가 lock-contention(심각도 98%)으로 잡던 오탐
- 끝 측정 중에 ptxas·sol 정적 작업을 프로파일러와 동시에 돌려 측정을 오염시키던 문제: 프로파일러가 끝난 뒤에 실행
- 끝 측정의 추적이 가끔 커널·API 기록을 통째로 잃던 문제(cartpole7 1회차, cartpole8 0회차): 측정 끝의 flush·exit 명령이 강제 플러시가 아니어서 다 차지 않은 CUPTI 활동 버퍼가 버려짐, 이제 강제 플러시
- 카운터 패스가 없을 때 수리 지시의 grid·block·regs·smem·waves가 `-`로 비던 문제: 추적 기록의 실행 모양, 정적 자원, sol.json의 waves로 채움

## [0.12.14] - 2026-12-14

### Fixed
- 수리 에이전트의 kbench가 경로를 안 주면 메인 폴더의 옛 바이너리를 재던 문제: 프롬프트에 자기 작업 폴더 빌드를 재는 정확한 명령, 바뀔 때마다 재라는 지시, `tfa_native_structure` 안내; kbench 결과 파일은 커밋에서 뺌
- 추적이 커널 기록을 놓친 측정(커널이 스텝의 50% 미만) 하나로 실행 전체를 실패시키고 첫 설계로 되돌리던 문제: 다시 측정(cartpole7 라운드 1의 145배가 이렇게 버려짐)
- 하드웨어 카운터 패스가 건너뛰어지던 문제: 하니스가 주입 DLL 없는 `tools/target`의 fta-prof를 `dist`보다 먼저 집음, 이제 `dist` 먼저
- 카운터 패스가 끝까지 못 가던 문제: 1회성 보정 커널·작은 헬퍼까지 골라 기다리다 대상이 먼저 끝남, 전체 GPU 시간 1% 미만 커널은 고르지 않음
- 진단의 deep pass 결과가 전부 버려지던 문제(`where_` 키를 못 읽음)
- 진단의 `fta-prof disasm`이 바이너리를 안 받아 매번 실패하던 문제
- 진단의 레이스·NaN 검사가 `--fta-final` 없이 실행돼 바로 종료되던 문제
- 수리 항목의 감사 근거가 C++ 커널 시그니처에 잘려 내용이 0바이트이던 문제: 커널 이름만 남김

## [0.12.13] - 2026-12-14

### Fixed
- 공식 스텝 시간을 단계 계측 빌드(`-DFTA_REGIONS`, 레지스터·공유 메모리 더 씀, 넘침 생김)로 재던 문제: 측정 뒤 계측 없는 빌드를 3번 돌린 중앙값으로

## [0.12.12] - 2026-12-14

### Changed
- 시간 지도: `gap.json` 단계마다 스텝당 µs와 `outside phases`(grid sync 대기 등 나머지)를 넣어 커널 시간과 합이 맞게, 가장 느린 단계·수리 항목·되돌림 비교가 모두 이 값으로(한 번 실행 시간 평균은 16번 도는 단계를 1/16로 보이게 함)
- 수리 지시: 시간 지도의 큰 줄부터 크게 고치라고

### Added
- B12: "Be bolder. We can create something of our own. Don't be afraid to boil the ocean." (모든 플래너·워커·수리 프롬프트 앞에 들어감)

## [0.12.11] - 2026-12-14

### Changed
- 첫 설계 지시에 도메인 규칙 파일(`domains/rl-env.md`·`sim.md`)을 통째로 넣음: 지난번 넣은 RL 첫 설계 규칙이 프롬프트에 연결되지 않아 읽히지 않던 문제
- 첫 설계 목표 CPU 대비 100배 → 110배

### Added
- fta-core `warp_reduce<W>`: W 레인 묶음 축소. 훅이 직접 짠 서브워프 축소를 막아 넘침 없는 설계를 포기하던 문제

### Removed
- 판정기 규칙 (c)의 "수리 한 번 뒤 설계 한계 3배 초과 → 플래너": 한계가 이상치로 깔린 메가커널은 개선 중에도 매번 재계획됨, 3% 미만 정체 규칙만 남김

### Fixed
- 판정기가 수리를 골라도 매 라운드 재계획으로 넘어가던 문제: GPU가 쉬지 않는데 호스트 대기 비율만 보고 붙이던 `host-sync` 분류 삭제(GPU 유휴는 `gpu-idle`이 잡음)
- 단계 기록 표본을 k번째마다 골라 블록마다 같은 순서로 쌓인 기록 중 특정 단계(블록 0 롤아웃)가 통째로 빠지던 문제: 실행 중간 구간을 통째로 씀
- 단계 비율을 실행마다 가장 느린 블록 기준으로: 한 블록만 하는 롤아웃과 느린 블록(straggler)이 평균에 묻히지 않게
- 하드웨어 카운터 패스가 매번 0회로 끝나던 문제: 러너가 CUDA Graph로만 실행해 프로파일러가 커널을 다시 돌리지 못함, 카운터 패스에서만 `FTA_EAGER`로 직접 실행
- 빌드 뒤 레지스터 넘침(ptxas)이 있는 커널을 측정 전에 슬롯 수리로 보냄: SPEC에는 있었는데 코드가 빠져 첫 설계가 넘친 채 측정되던 문제(수리 횟수를 다 쓰면 그대로 검증·측정)

## [0.12.10] - 2026-12-14

### Changed
- RL 첫 설계 규칙 추가(`domains/rl-env.md`): 카트폴 루프가 74배→110배로 찾아낸 방법을 처음부터 설계에 넣게
- 속도 개선 라운드 기본값 3 → 6 (판정기 멈춤 규칙이 먼저 끝냄)

## [0.12.9] - 2026-12-14

### Changed
- 느려서 되돌린 라운드가 있으면 다음 수리·재계획에 단계별 시간(최고 라운드 → 되돌린 라운드, 많이 느려진 순)을 넘김

### Fixed
- 커널 안 단계 비율이 블록 시계 차이로 실행 수를 두 배로 세어 절반으로 나오던 문제: 블록당 실행 수로 나눠 스텝 기준 비율로

### Removed
- 판정기 `fix_cost_model`(예측 빗나감 2배): 비용 모델을 다시 돌려 같은 판정을 반복할 뿐 아무것도 고치지 않던 단계

## [0.12.8] - 2026-12-14

### Fixed
- 커널 안 단계별 시간이 이름순 앞 4개만 넘어가 가장 큰 단계(롤아웃·AdamW)가 빠지던 문제: 전부 넘기고 큰 순서로 정렬
- 단계 비율이 한 실행 안 반복 횟수를 빼고 계산되던 문제: 실행당 합으로

## [0.12.7] - 2026-12-14

### Fixed
- L2 검증이 setup 커널을 돌리지 않아 setup이 채우는 버퍼가 쓰레기값으로 남던 문제: L2도 실행과 같게 초기값 → setup(기록 난수) → 기록 입력 순으로 시작
- 스펙 검사 금칙어가 `old_logp` 같은 식별자에 걸리던 문제

### Removed
- 검증 전 1바이트 스필로 수리를 띄우던 스필 관문, 선언 레지스터·공유 메모리가 측정값과 정확히 같아야 하던 계약 검사
- 메모리 점검의 128B 정렬·동시 실행 예측 불일치 실패(기록만 남김, VRAM 초과만 실패)
- 수리 기회 없이 끝에 실패시키던 lint 관문(주석은 작성 시 훅이 막음)
- 호출처 없던 수치 비교 엔진(numerics.rs 536줄)과 그것을 검사하던 스펙 스텝, 실제와 다르던 numerics.md를 실제 판정 규칙으로 교체

## [0.12.6] - 2026-12-14

### Added
- 계약 `rng_once`: `loop:` 커널 안에서 반복마다 뽑는 난수와 실행당 한 번 뽑는 난수(셔플 등)를 한 커널에 함께 둘 수 있음
- `## Measured`에 측정된 지연 전부(f64 FMA, 공유 메모리 읽기, 블록·그리드 동기화, 그래프 노드, SM 수)

### Changed
- 왕복 금지 규칙의 우회 길을 막음: 지속 버퍼, 읽으며 쓰기 선언, `repeat` 안 자기 왕복도 왕복으로 판정
- 커널 하한 합이 이상 하한보다 낮으면 커널별 하한을 이상 하한 몫으로 올려 판정기가 지연 바운드 커널을 오판정하지 않음, 보정 기록에서는 제외
- 첫 설계 원칙(이상 하한에서 시작, 모든 스레드가 매 단계 일함)을 재설계 지시문과 설계자 문서에도 넣고, 시작 측정이 없어도 빠지지 않게 함
- 계약서 예시를 커널 하나(`loop:`) 설계로 교체
- `## Measured`는 계약 커널만 싣고, 오래된 자원 측정은 싣지 않음
- 문서가 첫 설계 목표(CPU 100배·PyTorch GPU 10배)와 맞게: SKILL.md·README·판정 문서·`tfa sol` 목표 문장의 "정확성이 유일한 관문" 삭제, RL·시뮬 도메인 문서의 커널 여러 개 분할 안내를 커널 하나 설계로
- 실행 보고서(report.html)를 한국어로, 비교 기준(원본 CPU 또는 PyTorch GPU)을 이름으로 밝히고 느려졌으면 느림으로 표시
- 온톨로지 기법 추천은 모듈 카드가 이번 버전에 배치한 기법만(`none`·`v2` 제외), 각 기법 제목으로; 강화학습 고정 질의 3개 삭제
- `tfa native lint` 실패는 실행 실패
- 변경 요청은 계약·스펙에 반영한 뒤 줄을 지움(거절 선택지 삭제)
- FTA 자체 SPEC.md의 핵심 문장 5개를 실행되는 스텝으로 검사(`spec/steps/`)

### Removed
- 판정기의 차단 사유(`.tfa/blockers.jsonl`) 탈출구: 근거가 사실상 늘 붙어 정지 판정이 저절로 났음
- 허용 오차 1e-3 초과를 허락하는 `--allow-large-tolerance`, 실패 허용 목록·사용자에게 묻기 안내(numerics.md·kernels.md), 직접 시간 재기 안내
- 스펙 관리자 역할 문서(`agents/spec-keeper.md`, 실행되지 않던 역할)
- `tfa eval run`(만들어지지 않은 껍데기), 저장소에 남아 있던 `harness_h1/` 사본 68개와 `.fta-prof/launch` 실행 기록
- FTA SPEC.md의 낡은 문장: 없는 도구 등급·역할, 완료된 이력, CR-20(이유 적으면 통과)·CR-25(설계 3~4개 나열)

### Fixed
- 훅이 MultiEdit, Bash로 쓴 코드, 여러 줄 리덕션, `ptxas` 직접 실행, `Measure-Command`·`hyperfine` 시간 재기를 놓치던 문제, SPEC.md 같은 글에서 도구 이름만 써도 막던 문제
- 스펙 검사가 print·주석 안 파일 이름으로 손계산을 통과시키던 문제, 하드웨어 한도 숫자를 직접 쓰는 것, Cargo 스텝의 `src/` 미검사

## [0.12.5] - 2026-12-14

### Changed
- 첫 설계는 이상 하한에 닿는 골격(한 스텝 = 커널 하나, 데이터는 칩 안)에서 시작하고, 나쁜 후보부터 늘어놓고 비교하지 않음

## [0.12.4] - 2026-12-14

### Added
- 에이전트 지시문마다 `## Measured`: 최신 측정값(컴파일러 자원·끝 측정·하한)을 파일 출처와 함께 자동으로 넣음
- 훅이 직접 만든 측정(타이머 코드·손으로 돌린 자원 보고)과 fta-core 부품의 사본(Philox 상수·curand·셔플 리덕션 루프)을 막고, 쓸 도구·부품을 알려 줌
- `tfa spec check`: 하드웨어 숫자를 측정 파일을 읽지 않고 손으로 계산하는 확인 스크립트를 실패시킴
- GPU 기본 원칙 B11 "지연이 정하는 스텝은 span(가장 긴 의존성 체인) × 단계 지연이 시간이다: span부터 줄인다"와 용어집 항목 Span 추가
- 첫 설계 지시 강화: 목표 스텝 시간(CPU 기준 대비 100배, 파이토치 GPU 기준 대비 10배)을 주고, 후보 뼈대마다 `.tfa/sol.json` 숫자(대역폭·피크·span×실측 연산 지연)로 스텝을 추정해 하한에 가장 가깝고 목표 아래인 뼈대를 고르게 함. 다른 프로젝트 설계는 출발점이 아니라 참고로만

### Changed
- 계약 검사 `handoff`를 `round-trip`으로 바꿈: 스텝 안 커널 사이 전역 메모리 왕복은 이유를 적어도 통과하지 않음. 계약의 `handoff` 칸 삭제. B10은 "스텝당 커널 하나, 블록 사이 의존은 커널 안 grid sync·cluster barrier로"

### Fixed
- `tfa sol`의 예측 스텝 시간(`predicted_step_us`, 판정 기록의 예측값)이 이상 하한보다 낮게 나오던 문제: 커널 합계가 하한보다 작으면 하한으로 올리고 `predicted_floored_by_ideal`로 표시 (cartpole4: 3.25 → 49.5 µs)

## [0.12.3] - 2026-12-14

### Added
- 계약 검사 규칙 `handoff`: 스텝 안에서 한 커널이 쓰고 다른 커널이 읽는 `iteration`·`step` 버퍼(전역 메모리 왕복)는 `handoff: <이유>`가 없으면 설계 실패, 커널을 묶게 함 (B3, B10)
- `tfa go` 빌드 뒤·검증 전 레지스터 넘침(spill) 관문: ptxas가 넘침을 보고한 커널은 측정 전에 수리로 돌려보냄

### Changed
- GPU 기본 원칙 B3을 "전역 메모리는 스텝당 처음 한 번 읽고 끝에 한 번 쓰기, 그 사이는 공유 메모리, 로컬 메모리(전역 DRAM에 있음) 0바이트"로 분명히 하고, B10 "스텝당 커널 하나, 커널 사이 전역 왕복은 이유와 함께만" 추가
- 구조 점검표의 P5 판정을 실제로 오간 로컬 메모리 바이트로 바꿈 (실행되지 않는 경로용으로 잡아만 둔 스택은 통과, 예약/실사용 둘 다 표시)

### Fixed
- 결정론 끝 검사가 구간 측정 표시(`regions true/false`) 차이만으로 실패하던 문제 (cartpole3: 두 실행 해시가 같았는데 실패 처리)

## [0.12.2] - 2026-12-14

### Added
- 하한 계산에 연산 지연 반영: 탐침이 의존 FMA(f32·f64)·exp·셔플·공유 메모리 읽기 지연을 GPU별로 재고, 이상 하한은 단계마다 '동기화 + max(축소 사슬 지연, 일 ÷ 최고 성능)'의 합으로 계산(cartpole3: 19.8 → 49.5 µs). 실측이 하한보다 빠르면 `bound_broken`으로 하한 모델 오류 표시
- 구조 점검표 `tfa native structure` (MCP `tfa_native_structure`): 커널마다 스텝당 실행 수, 그리드 × 블록, 웨이브, 이론·실제 점유율, 정적·동적 공유 메모리와 실제 사용량(wavefront), 레지스터, 로컬 메모리, DRAM 실측 ÷ 필요량, 다른 커널이 읽는 전역 메모리 바이트, 스텝 중 호스트 복사·동기화를 한 표로, P4·B1/B3·B5·P5 판정 표시. REPORT.md·report.html 맨 앞, 수리 항목에도 들어감. `--prof`로 예전 실행도 다시 계산
- 측정기에 정적 공유 메모리, L1·L2 적중률 추가
- `tfa go`: 수리 2라운드 뒤에도 검증 실패가 소수점까지 똑같으면 수리를 멈추고 하네스·truth 대응을 의심하라고 끝냄 (`same_failure`, preflight `p1_same_failure_stops`) — 카트폴 재실증에서 FTA 버그로 3라운드를 헛쓴 문제

### Removed
- `tfa doctor`의 nsys 점검 (FTA는 nsys를 쓰지 않음, 측정은 fta-prof)

### Fixed
- L3 분포 검사 판정: 네이티브와 기준 시드 거리의 '중앙값' 대신 '가장 가까운 시드' 거리로 비교. 시드 3개일 때 맞는 빌드를 틀렸다고 하는 비율이 높던 것(cartpole3 0.0925 대 0.0921 탈락)을 약 5% 순위 검정으로 고침
- 학습 중 기록값 재생(`FTA_REPLAY_MODULES`): 경계 텐서가 없는 커널(셔플 등)에서 실행 전체가 멈추던 문제, 루프 커널의 호출별 기록을 한 번 실행분으로 묶음

## [0.12.1] - 2026-12-14

### Added
- `tfa native lint` 규칙 `loop-rng-direct`: 루프 커널이 `fta_rng_at` 없이 기록된 난수(`.injected[`)를 직접 읽으면 잡음
- 결정론 검사 출력에 버퍼별 해시를 넣어, 실패 시 어느 버퍼가 다른지 이름으로 알려 줌

### Changed
- 모든 에이전트 프롬프트 맨 앞에 GPU 기본 원칙 B1~B9와 함께 최적화 순서 P1~P7도 넣음 (예전엔 GLOSSARY.md 참조 한 줄뿐이라 planner가 못 볼 수 있었음)
- 첫 설계의 온톨로지 검색에 과제 지시문을 넣지 않음 (MoE 같은 무관한 기법이 끌려오던 문제), judge 이유가 있는 재설계 때만 씀

### Fixed
- 루프 커널(`loop:`) L2 검증: 한 번 실행에 쓰는 모든 행을 기록하고(예전엔 첫 행만), 난수 호출 번호를 루프 횟수만큼 올림 — 카트폴 재실증에서 맞는 코드도 1스텝에서 실패하던 원인
- 루프 커널 난수 주입: 호출마다 개수가 다른 기록(끝난 환경만 리셋)을 (시작 위치, 개수) 표로 넘기고, 원본이 하지 않은 호출·기록보다 많은 뽑기는 Philox로 (예전엔 균등 분할 가정·NaN 채움으로 첫 리셋과 지평 이후에 어긋남)
- L2 재생(bisect) 때 경계 텐서가 없는 커널(셔플 등)도 실제로 실행: 예전엔 건너뛰어 순열 버퍼가 쓰레기로 남고, 다음 커널이 그 인덱스로 범위 밖을 읽어 CUDA 700과 NVIDIA 드라이버 오류(이벤트 153)가 났음
- 지평 이후 출력이 NaN이면 분포 차이(KS 1.0) 대신 그 스텝과 이유를 바로 알려 줌

## [0.12.0] - 2026-12-14

### Added
- 계약서 커널 필드 `loop: <dim>`: 반복을 커널 한 번 실행 안의 루프로 (상태·가중치를 공유 메모리·레지스터에 둔 채), 난수 호출 번호(`fta_rng_at`)·스텝당 호출 수·L1 난수 주입(회차별)까지 맞춤
- `tfa sol` P4 메모: 블록 하나짜리 커널만 도는 반복을 찾아 `loop:` 로 합치라고 알림 (`design.loop_candidates`)
- judge 규칙 (g): 스텝당 8번 이상·1 웨이브 미만·설계 하한 2배 초과로 도는 커널은 수리가 아니라 planner 재설계로
- planner 설계·재설계 과제마다 온톨로지에서 문제에 가장 가까운 기법 12개를 넣음 (알고리즘·스텝 함수·문제 크기·퍼시스턴트 롤아웃·작은 문제·업데이트 융합·judge 이유로 검색)

## [0.11.0] - 2026-12-13

### Changed
- 커널 슬롯의 기법 메뉴를 커널마다 의미가 가까운 6개로: 커널 이름·종류·설명·읽고 쓰는 버퍼와 원본 알고리즘을 임베딩해 온톨로지 전체에서 가장 가까운 기법을 고름 (예전엔 슬롯 종류만 보고 7~21개를 붙여 카트폴에 리플레이 버퍼·로짓 마스크 같은 무관한 기법이 올라옴). 임베딩 색인이 없으면 예전 방식

## [0.10.0] - 2026-12-13

### Added
- 계약 검사: 난수를 쓰고 한 스텝에 여러 번 실행되는 커널은 첫 실행 말고 다른 실행 시점의 L1 케이스도 있어야 함 (카트폴 실증에서 gather 버그가 첫 실행 테스트에 숨었던 문제)
- 학습 로그에 스텝별 `wall_s` 열

### Changed
- `tfa go` 기본값: 정확도 수리 0 → 3회, 속도 수리 1 → 3회 (실증에서 속도 개선판이 검증 실패 한 번에 바로 버려지던 문제)
- L4 시간은 프로그램이 보고한 학습 시간만 사용 (첫 실행의 빌드 시간 제외)
- 작업자 지시: 보조 함수는 `static __device__`에 모듈 이름으로 시작 (실증의 `dmul` 이름 충돌)

### Fixed
- `spec.yaml`을 다시 쓸 때 하네스가 모르는 절(계획 에이전트의 `computation:` 답변)이 지워지던 문제

## [0.9.0] - 2026-12-13

### Added
- 실증: 카트폴 PPO로 계획→작업자→빌드→검증→원인 좁히기→수리→재계획→끝 측정→판정→속도 수리→보고서 전체 흐름이 처음으로 끝까지 이어짐 (초당 31,005 → 685,700 환경 스텝, 22.1배, 검증 L1·L2·L3 통과, 드라이버 오류 0건)
- L4 학습 결과 비교 동작: 네이티브 프로그램이 스텝마다 끝난 에피소드 평균(`episodic_return`, `episodic_length`)을 비동기로 기록하고, 원본이 실제로 학습한 샘플 수(`global_step`)에 맞춰 학습
- 역할별 모델 지정 (`tool_registry.yaml`의 `models:`: 계획·수리 opus, 작업자 sonnet)
- 분석 노트(`analyses/*.md`)를 온톨로지 검색에 포함 (`note` 종류, 2,688개 조각, 검색 정확도 그대로)
- FTA 코드 전체 주석 0개를 지키는 테스트
- 에이전트가 플러그인 테스트 정답 파일(`harness/tests/fixtures`)을 읽지 못하게 막음

### Changed
- 온톨로지·분석 노트·집계 문서를 전부 표준 영어로 (분석 노트 632개 번역)
- fta-prof는 측정 대상에게 기록 후 스스로 끝내라고 요청하고 3초 뒤에만 강제 종료, 계수기 측정은 `metrics.json`을 쓰고 스스로 종료 (GPU 작업 중 강제 종료가 드라이버 오류의 원인)
- PM 샘플링 버퍼가 차면 풀고 이어서 수집
- 결정론 점검은 타임라인 측정 결과와 깨끗한 실행 1회를 비교
- 원인 좁히기(bisect): 기록값 자료형 변환·버퍼 단위 끼워 넣기, 어긋나는 시점이 뒤로 밀린 모듈을 원인에서 제외
- 계약서 테스트 케이스 크기가 기록 데이터와 다르면 계획 단계에서 거름
- 용어집 이름을 코드 이름에 맞춤 (Kernel test (L1)·Step test (L2)·Rollout statistics test (L3)·Training-outcome test (L4), Native rebuild), 끝난 변경 요청을 설계에 흡수

### Removed
- FTA 코드의 주석 288개, 실행 스크립트·Cargo.toml 주석
- 네이티브 `--samples` 옵션과 잘못된 환경 샘플 계산 (`--steps`만 사용)
- 근거 없는 기법 항목 `kernel-attribute-dump`, 삭제된 `whatif` 명령 안내 문구, 쓰이지 않던 PM 타임라인 연결

### Fixed
- 측정 중 블루스크린·드라이버 오류(nvlddmkm 153): 강제 종료 대신 정상 종료
- 깊은 측정에서 레지스터 스필 진단이 빠지던 문제
- 이어 하기 때 끝난 작업을 다시 보내던 문제, 모듈 간 커널 이름 충돌로 링크가 실패하던 문제
- 계약서의 측정 출처 경로를 정답 파일 읽기로 잘못 잡던 코드 검사
- doctor가 측정기를 못 찾거나 오래된 측정기를 쓰던 문제

## [0.8.0] - 2026-12-13

### Added
- 사전 점검 사례 6개 추가 (총 17개): 카트형 로컬 메모리 벽 재생, 빈 판정 멈춤 방지, 작업 폴더에서 보낸 요청, 재설계 후 측정, kbench 실행당 하한, MCP·도구 목록 일치
- `sol.json` 커널에 `l1_free_bytes`, `spill_bytes`, `launches_per_step`
- 실제 에이전트 실행의 시작에 `tfa doctor`, 검증된 빌드의 끝에 결정성·CUDA Graph·메모리 감사
- 모듈 카드 기본 출력을 GPU 브리핑으로 (sim 372줄 → 41줄), 쓰이지 않던 카드·배치 데이터 3,734줄 삭제

### Changed
- 판정기: 스필이 있거나 하한 2배 넘는 커널은 roofline이 아님. 로컬 메모리가 L1 여유를 넘으면 진단. 귀속 안 된 시간 20 % 넘으면 진단. 규칙(f)은 큰 커널이 하나 이상일 때만
- 빌드 뒤 `tfa sol` 재실행. 끝 측정은 약 100 ms마다 동기화 (WDDM 2초 한계 회피). 하한 측정은 협력 실행
- 재설계 뒤에는 수리 대신 먼저 측정. 병합 충돌은 해당 모듈 수리로
- 슬롯 헤더는 보정된 예측 사용, 예전 보정 저장소 삭제

### Fixed
- 사용 기록 역할 변수(`FTA_ROLE`), 공백 포함 경로의 ptxas 인자, 작업 폴더 상태 해시가 프로젝트 해시를 덮어쓰던 문제

## [0.7.0] - 2026-12-13

### Added
- `tfa preflight`: 비싼 실측 전에 가짜 에이전트·재생으로 흐름의 실패 갈래 11개를 몇 분 안에 점검 (속도 라운드, 판정 입력, 진단 숫자, 되돌리기 일관성, 재설계 실패, 변경 요청 반영, Windows 빌드 오류 경로, 낡은 GPU 잠금, 지시문 검사)
- 진단·속도 수리 전에 하네스가 직접 ptxas 자원, 깊은 측정 결과, SASS 분석을 모아 수리 항목에 붙임 (`.tfa/diag/`)
- `contract-shape.md`: 계약서 필드별 설명과 2D 입자 예시. 에이전트 지시문 저장 (`.tfa/agents/*.prompt.md`)
- 스펙: rebuild/evolve 모드 구분 (CR-30), 용어집 Rebuild mode·Evolve mode

### Changed
- 속도 라운드가 자체 카운터(`--speed-repairs`, 기본 1)를 가짐. 끝 측정 실패·커널 귀속 50 % 미만은 실패 판정
- 판정기는 항상 최신 `sol.json` 하한을 쓰고, 재설계 규칙(a)은 실측이 설계 하한의 2배 이내일 때만 적용. 후보 기록은 실행·계약서별로 거르고 되돌리기는 기록을 추가하지 않음
- 보정은 하한 3배 이내 커널이나 멈춘 실행에서만 배움
- 재설계는 바뀐 모듈만 다시 채움. 재설계 실패는 실행을 끝냄. 설계자 지시에 열린 변경 요청과 스펙 검사 결과 포함
- GPU 잠금에 pid·시각 기록, 낡은 잠금 해제. 시간 초과 시 프로세스 트리째 종료. 에이전트는 그 GPU용으로만 빌드하고 흐름 설정과 역할별 MCP만 받음
- 역할별 지시문을 하나로 맞추고 `interfaces.md`를 에이전트용으로 좁힘. 내부 개발 메모는 `docs/NATIVE_REBUILD_INTERNALS.md`

### Fixed
- Windows 역슬래시 경로 빌드 오류가 담당 모듈 수리로 가지 않고 재설계로 가던 문제
- 되돌린 뒤 하한 파일·헤더가 새 계약서에 머물던 문제

## [0.6.0] - 2026-12-13

### Added
- `harness/tool_registry.yaml`: `tfa`·`fta-prof` 도구 전부의 단일 목록(tier core/on_demand/cli_only, roles, "Use when" 한 줄, upstream_trigger). MCP 도구 목록과 설명은 여기서 생성.
- `tfa mcp --role planner|spec`: 역할마다 core 도구 10개 이하만 노출(기본 planner).
- MCP 도구 `tfa_judge`, `tfa_calib`, `tfa_spec_check`, `tfa_contract_request`, `tfa_glossary_check`, `tfa_native_resources`.
- 도구 사용 기록 `.tfa/tool_usage.jsonl`(MCP 호출·CLI 실행마다), `tfa eval report` 가 도구별 합산(`tool_ledger.json`).
- 판정·검증 결과의 `next:` 안내: judge 진단 → `fta-prof run --mode deep`·`fta-prof check`, verify 실패 → `tfa bisect`.
- `tfa kbench <kernel>`, `tfa verify --determinism`, `tfa native graph-check`, `tfa native mem-audit`.
- `fta-prof check --tool synccheck`·`--tool nan`(NaN/Inf 를 처음 쓴 커널·버퍼·위치), racecheck 가 전역 메모리 경쟁도 잡음, `fta-prof disasm`(뜨거운 명령을 SASS 와 정체 원인으로).
- 스펙: CR-25 열린 질문(하네스가 강제), CR-26 용어 검사 범위, CR-27 비싼 실행 전 사전 점검, CR-28 남은 도구. 용어집 핵심 철학 15~17, 용어 Open question·Candidate design.
- `tfa selftest`: 계약서·의존 lint·판정 안내·도구 목록에 틀린 것을 심어 잡는지 확인.

### Changed
- `tfa go` 는 네이티브 재구축 흐름 하나(`tfa_go` 가 MCP 진입점), `tfa report` 는 네이티브 보고서.

### Removed
- `fta-prof static`(→ `fta-prof disasm`), `fta-prof` MCP 도구 otlp·launch·attach·daemon·trigger·symbolize·findings·report·flame(CLI 전용으로), 쓰이지 않던 함수 `native_rec::call_of`.
- 함수 단위 패치 흐름과 그 명령·MCP 도구: `tfa profile`, `plan`, `query`(→ `tfa onto search`), `init`, `tolerance`, `record`, `diff`, `gate`, `bench`, `compare`, `check`, `enable`, `disable`, `shadow`, `fuzz`, `status`, `map`, `port`, `rules`, `log`, `go <unit>`, `report`(단위 보고), `tfa go --flow`·`tfa report --native` 옵션, MCP `tfa_go_native`, `tfa_card_build`·`tfa_card_coverage`·`tfa_selftest`·`tfa_eval`(CLI 전용), 프롬프트 `port_kernel`.
- 파일: `harness/src/unit.rs`, `harness/src/benchx.rs`, `harness/shim/tfa_shim.py`, `action.yml`(GitHub Action `tfa check`).

## [0.5.0] - 2026-12-13

### Added
- `tfa judge`: 끝 측정에서 다음 수를 정하는 판정 상태 기계(재설계·수리·설계자 반환·비용 모델 고치기·진단·멈춤, 규칙 a~f). 판정마다 `.tfa/candidates.jsonl` 에 기록하고, 네이티브 흐름이 이 판정으로 갈래를 탐.
- `tfa calib show` 와 GPU별 보정 기억: 칸 종류마다 실측/예측 비율을 기억해 다음 프로젝트의 `tfa sol` 예측을 보정.
- `tfa native resources`: `-Xptxas -v` 로 커널별 레지스터·스택·스필·공유 메모리를 `.tfa/native/resources.json` 에 기록(빌드마다 자동). `tfa contract check` 가 선언과 다르면 실패.
- `tfa sol`: 커널별 웨이브 수·꼬리 비율·SM당 블록·로컬 메모리 작업 집합과 L2 왕복 하한·스트림 간 동시 실행 여부.
- `fta-prof` 깊은 측정의 `stage_share`: 묶인 커널 안에서 파일·함수별 시간 비율.

### Changed
- gap 분류에 텐서 파이프 사용률(`tensor_pct`) 추가.
- `tfa onto search`: 정확 조회 → EmbeddingGemma 2 벡터만. BM25 대체 경로 삭제.
- README 새로 씀, 온톨로지 빈 영역은 `docs/ONTOLOGY_GAPS.md`.
- 스펙에 CR-19(커널 변형), CR-20(출력보다 시스템 먼저), CR-21(프로젝트 원장) 추가, 용어집 핵심 철학 12~14, 용어 Variant·Ledger.

## [0.4.1] - 2026-12-13

### Changed
- 지침에 소유권 명시: Claude 가 FTA 가 만드는 네이티브 프로그램의 주인(SKILL.md), 역할마다 소유 범위(설계자: 프로그램 설계, 스펙 관리자: 스펙, 작업자: 모듈, 수리: 손댄 코드, 판정: 전략). 용어집 핵심 철학 11번.

## [0.4.0] - 2026-12-13

### Added
- 살아 있는 스펙: 프로젝트마다 영어 `SPEC.md` 하나(지금 사실만, 이력은 git)와 재현 가능한 코드 `spec/steps/`. `tfa spec check` 가 step 을 모두 실행하고 step 없는 주장·고아 step·안 쓰는 용어·피할 말·과거형 잔재·처리된 변경 요청을 실패로 잡음. `tfa contract request` 로 계약 이탈을 변경 요청으로 남김, spec-keeper 역할.
- 용어집: FTA 용어집 `GLOSSARY.md`(핵심 철학 8개, 용어마다 고정 id·정의·피할 말)와 과제별 용어집(`SPEC.md` `## Glossary`), `tfa glossary check`.
- 첫 사용 자동 구성(`tfa bootstrap`, baseline·go·native new·세션 시작 훅에서 호출): 저장소 언어·빌드에 맞춘 SPEC.md·spec/steps·용어집·주석 금지 설정, 덮어쓰지 않고 여러 번 실행해도 같음.
- `tfa contract check`: 설계를 좌우하는 미지수(`unknowns:`)의 측정값·위치, 다른 모듈이 읽는 버퍼의 `units:`(raw/scaled), 카운터의 `mutated_by:`, 커널 `resources:` 대 장치 한도(sm_120 블록당 99 KB)를 검사.
- `tfa baseline --external-oracle "<cmd>"`: 기존 프로그램의 자체 검사 명령을 정답 출처로 등록(제자리 수정 모드 없음).
- `tfa report --native`: 커널별 예측 대 실측을 SPEC.md `## Measurements` 에 되쓰고 `kernels.svg` 그림을 만듦, 열린 변경 요청이 있으면 끝나지 않음으로 보고.
- `tfa native lint` 규칙 `comment`(프로젝트 코드 주석 금지)와 `module-import`(모듈 사이 임포트 금지).
- FTA 자체 `SPEC.md`: 다음 작업을 변경 요청 21개로(검증 도구 포트폴리오와 증명 단계, 변이 검사, 하한 차이 전략, 방어 코드 금지 등).
- 이론 우선 설계: 계획 단계에서 `tfa sol`의 하한과 GPU별 보정 예측값(`predicted_us`)으로 커널마다 설계를 골라 계약서와 칸 머리에 적음. 끝 측정의 예측 대비 실측으로 모델 상수를 자동 보정(`calib/<gpu>.json`).
- `tfa onto update <url>[@sha]` / `--refresh`: 저장소 추가·갱신을 한 명령으로(고정 커밋 → 에이전트용 꾸러미 → 근거 검사·중복 거부 → 카드 배치 → 메뉴·증분 색인 → `validate --strict`·coverage·검색 평가가 나빠지면 통째로 되돌림). `tfa onto place`.
- 에이전트별 토큰·비용을 `flow.json`에 기록.
- C/C++ 레퍼런스 기록기: 빌드 플래그 훅(`-finstrument-functions`)과 작은 런타임으로 사용자 소스를 고치지 않고 정답·난수·저정밀·보류 시드·지평·측정을 남김. JSBSim은 속성 트리를 상태로 기록. JSBSim 1.3.0 F-16 4대와 C++ 진자 평가 과제로 확인(기록한 난수로 재실행 시 비트 단위 동일).
- 기록기가 실제 사용자 코드 형태를 받음: PyTorch PPO(`nn.Module`·optim·torch 난수), 클래스형 환경·에이전트, numpy 전역 난수와 Python `random`, 큰 함수 하나로 된 학습 루프. 평가 과제 4개(`torch_ppo`, `class_ppo`, `legacy_rng_ppo`, `bigloop_ppo`) 추가, 7개 모두 `tfa baseline` 통과.
- `tfa onto place`: 부품이 품지 않은 `part:` 배치를 칸/도구/`none` 으로 옮기고 `ontology/cards/parts_backlog.yaml` 에 기록, 칸 종류 주인 카드의 `none` 거부를 다른 카드에도 적용.
- `tfa onto search --include-inactive`, `--per-chunk`; `tfa onto eval --include-inactive`.
- `fta-prof run --mode deep`: 소스 줄 합계(`metrics.json` 의 `hot_lines`, 보고서 `hot-line` 항목; 커널의 모든 PC 표본을 `file:line` 으로 합침), `--skip-launches N`(초기화·찬 캐시 실행을 건너뛰고 측정), `--hot-pcs`(기본 8 → 32), `--hot-lines`(기본 20). MCP `fta_prof_run` 에도 같은 인자.
- `tfa card <module> --all`: 기본 출력은 아직 적용할 기법만(`none`/`v2` 와 fta-core 부품·생성기·하네스가 이미 품은 기법은 개수만).
- `tfa onto search`: 온톨로지 조각을 임시 폴더에 캐시(파일이 바뀔 때만 다시 읽음, 호출당 약 1.2초 → 0.03초).
- `.mcp.json` 에 `fta-prof mcp` 서버 등록.

### Fixed
- `fta-prof` 루프라인이 텐서 코어 커널을 FP32 FLOP 만 보고 `latency` 로 오분류하던 문제: 텐서 파이프 사용률로 `compute(tensor)` 판정, 보고서에 `tensor %` 열. `compute-bound` 규칙도 텐서 파이프를 봄.
- `fta-prof` 실시간 스텝 감지가 사후 분석과 다른 주기 문턱(0.9)과 NVTX 규칙을 쓰고 처음 8개 커널에서 주기를 영구 고정해 안쪽 루프를 한 스텝으로 잡던 문제: 사후 분석과 같은 함수(0.995, `step|iter|train|epoch`)를 쓰고 커널이 두 배로 쌓일 때마다 다시 판정.
- `fta-prof launch`/`attach`: 실행 기록을 현재 폴더 대신 사용자별 폴더(`%LOCALAPPDATA%\fta-prof\launch`, `~/.cache/fta-prof/launch`)에 두고 끝난 프로세스 기록은 청소, 기록이 없으면 시작하자마자 경고, CPU 표본이 없을 때 이전 창의 GPU 이벤트가 섞이던 창 시작 시각을 추적을 켠 시각으로.
- `tfa doctor`: R610+ 드라이버의 GPU 카운터 권한 안내를 NVIDIA App 경로로, `--fix` 의 모델 받기 실패 이유를 보여 줌, `nvcc --version` 중복 호출.
- 온톨로지: 배치 검사(`card coverage --placement`) 실패 291건, 가짜 커밋 17건과 깨진 이중 URL, 칸 메뉴로 새던 기법 70쌍, 생성기 허위 배치(`validate --strict`가 이제 잡음).
- `fta-prof`: RTX 50 계열에서 깊은 측정 카운터 세트가 통째로 거부되던 문제(거부 시 지표별로 골라 남김), CUDA graph 안 복사 레코드의 엉터리 타임스탬프로 스텝·임계 경로가 깨지던 문제, 계약 커널 이름 매칭.
- 가장 빠른 빌드로 되돌릴 때 작업트리가 남아 느린 작업이 다시 합쳐지던 문제.
- 기법 대표 제목·분류가 저장소 이름 중 사전순 마지막 문장으로 정해지던 문제: `ontology/TECHNIQUES.md` 를 정본으로 쓰고, 표에 없는 id 는 빌드가 끝에 덧붙임(동률은 짧은 이름 우선).
- 문서 근거 URL 이 `github.com/<repo>/blob/<commit>/https://…` 로 깨지던 링크 120건. 문서 출처 17개는 가짜 커밋(0000…) 대신 `source_kind: doc`; `tfa validate --strict` 가 가짜 커밋·URL 을 붙인 경로·`..`·`#L` 을 거부하고 옛 id(ALIASES.md)를 오류로 잡음. 분할된 문서 분석(`analyses/ref__x-*.md`) 링크.
- `tfa card coverage --placement` FAIL(부품 미포함 291건) → PASS. 칸 종류 주인 카드가 뺀 기법이 다른 카드를 통해 칸 메뉴로 새던 70건 차단. 생성 칸 메뉴를 칸당 20개로 제한(160개 → 20개 + 검색 안내).
- `tfa card build` 가 기존 id 의 카드 배정을 유지(제목 수정이 카드를 뒤섞지 않음, `tfa card rebuild` 는 전부 다시 계산).
- `tfa onto search` 가 같은 기법을 여러 줄로 채우던 문제(기법당 한 줄), `none`/`v2` 배치 조각을 기본 결과에서 뺌.
- `SCHEMA.md` 어휘 목록을 `vocab.yaml` 에서 생성, `PILLARS.yaml` 에 빠진 분류·병목 6개 추가, MCP 서버 안내를 네이티브 흐름 기준으로 갱신.
- 저정밀 판정(`fp32_ok`)에 실제로 f32로 돌지 않은 함수가 섞이던 문제.
- 학습 스텝을 스스로 찾은 실행과 명시한 재실행의 기록 범위가 달라 난수 재생이 어긋나던 문제.
- `__init__` 전의 `nn.Module`을 읽다 멈추던 문제, 호출마다 인자 형태가 다른 함수의 저정밀 재실행.

### Changed
- FTA 코드의 주석을 모두 지움(uncomment, 약 4,600개). 명령줄 도움말은 `help`/`about` 속성으로.
- 작업자는 빌드·테스트를 강제받지 않음(수리만), 생성 코드에 주석 없음; 칸의 설계·예측·기법 목록은 SPEC.md `## Kernel slots` 로. 없는 예제 경로를 테스트 픽스처로 바로잡음.
- 기본 흐름에서 에이전트는 설계를 한 번만 씀: 빌드·테스트·검증·시간 측정·프로파일 금지. 끝 점검(빌드 → verify → 측정)은 하네스가 기계로 한 번. 수리는 기본으로 끔(`--max-repairs`, `--speed-repairs`로 켬), 에이전트는 프로파일러 출력을 읽지 않음.
- 온톨로지: 대표 제목을 `TECHNIQUES.md` 정본에서 가져옴, 칸 메뉴 칸당 20개, 검색은 기법당 한 줄이고 `none`/`v2` 배치는 기본 제외, 어휘는 `vocab.yaml` 하나에서 생성.

## [0.3.0] - 2026-12-13


### Added
- 네이티브 재구축 흐름 전체(`tfa go --flow native`): 처음 측정 → 하한 → 계획(계약서) → 골격 생성 → 모듈 작업자 병렬 채우기 → 적대적 검증 → 끝 측정 → 수리 → 짧은 보고. 카트폴 PPO에서 처음부터 끝까지 동작, 검증 L1·L2·L3 통과, 초당 환경 스텝 19.5k → 335k(17.2배).
- 재계획 경로: 하한과의 차이가 구조 문제면 수리 담당이 계획 담당에게 돌려보내 계약서를 다시 나누고 골격을 재생성.
- 계약서 초기화 단계(`setup:`, `init:`)와 초기 상태 검사.
- 온톨로지 검색(`tfa onto index|search|eval`, MCP `tfa_onto_search`): EmbeddingGemma 2를 직접 짠 Rust/CUDA로 실행, 기법 id·경로 정확 조회 → 벡터 검색, 짧은 조각과 출처만 반환. 색인은 미리 만들어 함께 배포.
- 플러그인 설치: 이름 `fast-train-anything`, `scripts/install.sh`(릴리스 바이너리 받기, 실패 시 빌드), 플러그인 기준 경로로 MCP·훅 실행, `tfa doctor`(CUDA·드라이버·카운터 권한·TDR·임베딩 모델 점검).
- `fta-prof` 안전장치: GPU 카운터 수집만 PC 전체에서 하나씩 돌도록 잠그고(추적·NVML·CPU 수집은 동시 실행), 깊은 측정 전에 커널 시간 × 재실행 횟수가 GPU 응답 제한(TDR)을 넘으면 그 커널을 제외.
- `fta-cpu-prof`: Linux에서 깨운 쪽 스택·실행 대기열 지연·할당·GIL, Python 3.13·3.13t·3.14t, AMD Zen 4/5 Top-down.
- 조사 문서: 에이전트+벡터 검색 결합 구조, Rust/C++ 측정·계측 도구.
- 기법 온톨로지: 최상위 연구소와 저장소 609개에서 모은 기법 1,904개, 커밋 고정 출처, 기둥 분류(시뮬·학습·GPU·전후처리·기반), 별칭 정리.
- 모듈 카드 7장(sim, obs, policy, algo, runner, datapath, verify)과 카드 배치: 기법 4,050건마다 부품·골격 생성기·칸 메뉴·수리 메뉴·측정/검증 도구·v2·해당 없음 중 자리를 정함.
- 배치 어휘(`vocab.yaml`): 부품 22개, 생성기 기능 8개, 칸 종류 12개, 도구 자리 7개.
- 하네스 `tfa` v0.2: MCP 서버, `record`/`diff`/`gate`/`bench`, 심은 버그 20종 자기 검사(`selftest`), 백그라운드 작업(`job`), 카드 생성(`card build`, Rust).
- `tfa bench`: 시간 예산(기본 60초), 워밍업 제외, 값이 안정되면 자동 정지.
- 네이티브 재구축 흐름의 고정 인터페이스: 계약서(칸 종류 포함), 상태·배치·감사 타입, 훅 연결, 카트폴 PPO 픽스처.
- 기록기(`tfa baseline`): 레퍼런스를 한 번 실행해 명세·정답·난수·경계 텐서를 남기고, 저정밀·보류 시드·지평·L3 정답을 재실행으로 만듦.
- 하한 계산(`tfa sol`): 설계 하한과 이상적 하한. 이 GPU에서 잰 대역폭·연산·그래프 노드 지연·grid sync 지연을 씀.
- 계약서 검사(`tfa contract check`)와 골격 생성기(`tfa native new`): 아레나·SoA·플래그·모듈 크레이트·L1 테스트 생성, 칸 파일 머리에 기법 메뉴와 하한 기재.
- 적대적 검증기(`tfa verify`): 출력 센티넬, 문제 크기 고정, 보류 시드, 환경 사이 누수 검사, 저정밀 기준 허용오차, 상태 파일 조작 감지.
- 원인 좁히기(`tfa bisect`)와 학습 동등성 비교(`tfa train-eq`).
- 배치 검사(`tfa card coverage --placement`), 수리 감사(`tfa card audit`), 의존성 린트(`tfa native lint`), 훅(`tfa hook`).
- 짧은 끝 보고서(`tfa report --native`): 처음 속도, 끝 속도, 두 하한, 검증 통과 여부.
- 스킬: 44줄 지도, 완료 정의, 역할별 브리프(계획·작업·판정·수리), 명세·검증 문서. 속도 지시는 "하한보다 빠르게".
- 평가 세트: 카트폴 PPO, 2D 접촉 PPO, 진자 SAC.
- 측정 도구 `fta-prof`와 하위 크레이트(모델, CUPTI 바인딩, GPU 트레이스, GPU 지표, 정적 분석, NVML, CPU 프로파일러, 계측 API, 정확성 검사).
- `fta-prof` 분석: 임계 경로, "고치면 얼마나 빨라지나" 계산, 두 실행 통계 비교, 플레임그래프, Perfetto 출력, 상주 데몬과 이상 스텝 저장, 실측 천장 기반 루프라인.
- `fta-prof` GPU 깊은 측정: 하드웨어 카운터, 워프 정지 샘플링, SASS 명령어 지표, PM 샘플링(대상 프로세스 안에서), 계층 루프라인, 뜨거운 명령어를 소스 줄까지 연결.
- `fta-prof` GPU 기능: CUDA Graph 추적, 연산↔커널 연결, GPU 메모리·OOM 스냅샷, 통신·계산 겹침, 커널 내부 구간, 시계 보정, 측정 구간 API, 여러 rank 합치기와 느린 rank 찾기.
- `fta-prof` CPU: Windows 샘플러와 자체 언와인더·PDB 읽기, ETW 경로, Linux perf_event, Python 3.10–3.14 프레임 복원, GIL 보유 상태, 깨운 쪽 스택, 실행 대기열 지연, 메모리 할당 샘플링, CPU 카운터.
- `fta-prof` 출력: 정확성 검사(메모리 범위 초과·미초기화 읽기·경쟁 상태), 사후 심볼 해석, 열 지향 저장소와 질의, OpenTelemetry 프로파일 출력.
- 문서: 프로파일러 약 75종 조사(1차 출처 확인), 기능 체크리스트 50항목, 최상위 팀의 네이티브 재작성·에이전트 운용 방식 조사, 네이티브 재구축 설계서와 계획서.

### Changed
- L2·L3 통계 검증 허용 범위를 원래 코드의 시드 3개 사이 최대 분포 차이로 정함(단일 시드 KS 검정은 원래 코드끼리도 실패했음).
- 지평(horizon)을 저정밀 재실행에서 실제로 갈라지는 지점으로 잼.
- CUDA 빌드 기본값을 FMA 합성 끔(`FTA_FMAD=1`로 켬): 원래 코드와 일치 구간이 2,014 → 9,263 스텝 이상.
- 하한 모델: 이상적 하한 = 실행 1번 + 데이터 의존이 강제하는 동기화와 루프라인 중 큰 쪽, 설계 하한은 항상 이상적 하한 이상.
- `fta-prof` 하드웨어 트레이스(HES)를 기본으로 끄고 샘플링 버퍼를 약 1 GB → 160 MB로 줄임.
- 스킬 방향: 체크리스트 대신 구조로 이끄는 방식으로 바꿈. 작업자는 레퍼런스 코드 없이 명세와 정답만 받고, 생성된 골격의 칸만 채움.
- 수리 메뉴를 측정 규칙 매핑과 배치 파일의 합집합으로 만듦.
- 병목 규칙 id 목록을 한 곳(`techniques.rs`)으로 합침.
- 종료 훅: 같은 실패가 5번 반복되면 멈추고 실패를 `.tfa/stuck/`에 남겨 수리 담당에게 넘김.
- README: 제품 목표, 원칙, 흐름, 현재 상태와 실측값, 범위.

### Removed
- 카드 체크리스트 명령(`card init/check`, `facts`)과 Python 카드 생성 스크립트.
- 하한 지연 측정기의 Python 판(Rust로 옮김).
- 저장소에서 빌드 산출물(`target/`)과 Python 캐시 추적을 뺌.

### Fixed
- `fta-prof` 깊은 측정이 긴 커널을 여러 번 재실행하다 GPU 응답 제한을 넘겨 GPU 리셋·블루스크린을 일으키던 문제, 카운터 세션이 겹치던 문제.
- `fta-prof`가 반복 안쪽 루프를 한 스텝으로 잡아 속도를 수십 배 부풀리던 문제.
- 기록기: SAC 학습 구간 미포함, 스텝당 환경 수 오계산, 중첩 함수 난수 호출 번호, 역할 오분류, L2 호출 번호 한 칸 어긋남.
- `verify` 테스트의 가짜 바이너리가 f64로 행을 비교하던 문제, L1 케이스가 없는 모듈에서 `verify --module` 오류.
- PC 샘플링 힙 손상, 정지 원인 비율 중복 집계, PM 샘플링 미지원·조기 해제, SASS 지표 초기화 누락, 레지스터 넘침 진단 누락.
- 디버그 빌드에서 의존 그래프 뺄셈 넘침(`dag.rs`).
- CPU 프로파일러 테스트가 병렬 실행 때 CPU 부족으로 실패하던 문제.
- 정확성 검사 테스트가 라이브러리 빌드 여부에 따라 흔들리던 문제.
- 훅 테스트가 임시 폴더에 남은 `.tfa`에 영향받던 문제.

[Unreleased]: https://github.com/juyoung020/fast-train-anything/compare/v0.13.0...HEAD
[0.13.0]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.25...v0.13.0
[0.12.25]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.24...v0.12.25
[0.12.24]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.23...v0.12.24
[0.12.23]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.22...v0.12.23
[0.12.22]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.21...v0.12.22
[0.12.21]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.20...v0.12.21
[0.12.20]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.19...v0.12.20
[0.12.19]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.18...v0.12.19
[0.12.18]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.17...v0.12.18
[0.12.17]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.16...v0.12.17
[0.12.16]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.15...v0.12.16
[0.12.15]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.14...v0.12.15
[0.12.14]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.13...v0.12.14
[0.12.13]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.12...v0.12.13
[0.12.12]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.11...v0.12.12
[0.12.11]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.10...v0.12.11
[0.12.10]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.9...v0.12.10
[0.12.9]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.8...v0.12.9
[0.12.8]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.7...v0.12.8
[0.12.7]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.6...v0.12.7
[0.12.6]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.5...v0.12.6
[0.12.5]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.4...v0.12.5
[0.12.4]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.3...v0.12.4
[0.12.3]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.2...v0.12.3
[0.12.2]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.1...v0.12.2
[0.12.1]: https://github.com/juyoung020/fast-train-anything/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/juyoung020/fast-train-anything/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/juyoung020/fast-train-anything/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/juyoung020/fast-train-anything/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/juyoung020/fast-train-anything/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/juyoung020/fast-train-anything/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/juyoung020/fast-train-anything/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/juyoung020/fast-train-anything/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/juyoung020/fast-train-anything/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/juyoung020/fast-train-anything/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/juyoung020/fast-train-anything/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/juyoung020/fast-train-anything/releases/tag/v0.3.0
