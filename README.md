# fast-train-anything (FTA)

"이 학습 빠르게 해줘" 한 마디로, 기존 학습 코드(강화학습 + 시뮬레이션)를 Rust 호스트 + CUDA 커널 네이티브 프로그램으로 처음부터 다시 설계해 만들고, 결과가 원래와 같다는 것까지 자동으로 증명하는 Claude Code 플러그인입니다. 물리 엔진도 새로 짭니다.

## 설치

```
claude plugin marketplace add juyoung020/fast-train-anything
claude plugin install fast-train-anything@fast-train-anything
```

로컬 폴더에서는 `claude plugin marketplace add <이 폴더>` 후 같은 install 명령을 씁니다.

첫 세션에서 SessionStart 훅이 GitHub 릴리스 `v<버전>`의 미리 빌드한 바이너리(`tfa`, `fta-prof`, 주입 DLL)를 `<plugin>/dist/`에 받습니다. 직접 빌드하거나 점검하려면:

```
bash <plugin>/scripts/install.sh   # 릴리스 다운로드, 실패하면 cargo 빌드
tfa doctor                         # CUDA·드라이버·GPU 카운터 권한·TdrDelay·바이너리·임베딩 모델 점검과 고치는 법
tfa doctor --fix                   # 임베딩 모델(google/embeddinggemma-2) 받기
```

`/mcp`에서 다시 연결하면 `tfa_*` 도구가 뜹니다. MCP에는 역할별 핵심 도구(최대 10개, `tfa mcp --role planner|worker|repair`)만 보이고, 측정·진단·감사·판정·보고는 흐름(`tfa go`)이 스스로 돌립니다. 도구 목록과 쓰는 때는 `harness/tool_registry.yaml` 한 곳에 있습니다. 스킬은 `fast-train-anything:training-fast-anything`, 명령은 `/fast-train-anything:tfa`입니다.

## 원칙

1. **파이썬 코드는 새로 설계하고, 이미 네이티브인 코드는 그 자리에서 고친다.** 레퍼런스가 파이썬(PyTorch·JAX·MuJoCo 바인딩 등)이면 기록한 스펙과 계약서에서 새 네이티브 프로그램을 설계합니다. Rust·C++·CUDA 등 그 밖의 코드면 원본을 git 브랜치 `tfa`에 두고, 같은 측정 → 판정 → 수리 루프로 그 코드를 직접 고칩니다.
2. **질문 없이 끝까지 간다.** 설계 결정은 Claude가 내리고 결과를 보고합니다.
3. **측정은 처음 한 번, 끝에 한 번.** 쓸 수 있는 최적화는 처음부터 모두 넣습니다.
4. **계약서로 병렬 구현한다.** 설계자가 모듈 사이 약속을 정하고, 모듈마다 작업자 한 명이 동시에 커널 칸을 채웁니다. 빌드·검증·측정은 하네스가 합니다.
5. **첫 설계가 곧 합격선이다.** 첫 측정부터 CPU 기준 110배, PyTorch GPU 기준 10배. 설계는 한 번만 하고, 그 뒤는 측정과 수리 루프만 돕니다. 정확성은 검증이 지키고, 속도는 실측 그대로 보고합니다.
6. **Claude가 코드베이스의 주인이다.** 역할마다 소유 범위가 있습니다(설계자: 설계와 스펙, 작업자: 모듈, 수리: 손댄 코드, 판정: 전략).

핵심 철학 전체(정확한 용어, 전략과 전술, 주석 대신 설계 기록, 경계에서 한 번 검사, 바꾸는 비용에 비례한 계획 등)는 `skills/training-fast-anything/GLOSSARY.md`에 있습니다.

## 쓰면 일어나는 일

1. **환경 만들기:** `tfa bootstrap`이 저장소에 `SPEC.md`(설계 기록 하나: 용어집, 커널마다 무엇을 왜)를 만듭니다.
2. **기록:** `tfa baseline`이 원본을 한 번 돌려 속도와 정답을 기록합니다. 파이썬 원본은 정답 출력과 난수를, 네이티브 원본은 빌드·실행 명령과 정답(원본의 표준 출력, 또는 `--external-oracle` 검사 명령)을 기록합니다.
3. **하한:** `tfa sol`이 이 GPU에서 실측한 대역폭·연산·지연으로 이상적 하한과 설계 하한을 계산합니다.
4. **설계와 계약서:** 설계자가 커널 순서, 버퍼 배치, 스트림, 칸 종류, 자원(레지스터·공유 메모리)을 정합니다. `tfa contract check`가 단위·변경 주체·자원 한도를 검사합니다.
5. **골격과 병렬 구현:** `tfa native new`가 빠른 구조(아레나, SoA, CUDA Graph 한 개로 도는 러너)를 갖춘 골격을 만들고, 작업자들이 칸을 동시에 채웁니다.
6. **끝 측정과 검증:** 연산(L1) → 짧은 궤적(L2) → 물리량(L3) 순서로 적대적 검증을 통과하면 완료입니다. 학습 결과 비교(L4)는 뒤에서 이어집니다.
7. **판정과 수리 루프:** 하한 대비 격차와 시간 지도(단계별 µs)를 보고 수리하거나 멈춥니다. 수리 에이전트는 `tfa kbench`로 직접 재 가며 고칩니다. 느려지거나 실패한 회차는 검증을 통과한 가장 빠른 판으로 되돌리고 이유를 다음 수리에 넘깁니다.
8. **보고:** 처음 속도, 끝 속도, 두 하한, 검증 결과, 커널별 예측 대 실측 그래프.

## 스펙과 용어집

- 프로젝트마다 `SPEC.md` 하나가 지금 참인 것만 담습니다: 용어집, 막힌 미지수, 설계, 커널 칸, 변경 요청, 측정. 바뀐 내용은 고치고 지난 내용은 지웁니다(기록은 git이 가집니다).
- 코드는 주석 없이 씁니다. 이유는 `SPEC.md` 설계에 둡니다. `tfa native lint`와 stop 훅이 주석을 걸러냅니다.
- 에이전트와 도구는 표준 용어 하나만 씁니다. GPU 용어는 그 값을 재는 필드 이름(`sol.json`, `gap.json`)과 같습니다.
- FTA 자신의 루트 `SPEC.md`는 주장마다 재현 step(`spec/steps/`)을 두고 `tfa spec check`로 검사하며, 변경 요청 순서가 곧 개발 순서입니다.

## 구성

| 부품 | 역할 | 상태 |
|---|---|---|
| 하네스 `tfa` (`harness/`) | go, doctor, bootstrap, baseline, sol, judge, contract check·request, spec ask·check, glossary check, native new·lint·resources, card·card audit, verify, bisect, train-eq, report, job, onto search·index·update, explain, eval, selftest, 훅 | 명령별 테스트 통과 |
| 기반 부품 `fta-core` (`native/`) | 아레나, 스트림, CUDA Graph, 타일·리덕션·스캔, 난수, 융합 MLP, AdamW/Muon, PPO 손실, GAE, 러너 템플릿 | GPU 테스트 36개 통과 |
| 측정 도구 `fta-prof` (`tools/`) | CPU·GPU 병목을 몇 초 안에 측정: 타임라인, 깊은 카운터, PC 샘플과 소스 줄 합계, 루프라인, 정확성 검사, 오래 도는 학습에 붙기 | 대부분 완료 (`docs/FTA_PROF_CAPABILITIES.md`) |
| 온톨로지 (`ontology/`) | 저장소 592개와 문서 17개에서 모은 기법 1,904개, 근거는 커밋 고정 | 완료 |
| 카드 배치 | 7개 모듈 카드의 기법마다 자리 지정(부품, 골격, 칸 메뉴, 수리 메뉴, 도구) | 완료 |
| 온톨로지 검색·갱신 | `tfa onto search`(정확 조회 → EmbeddingGemma 2 벡터), `tfa onto update`(저장소 하나 추가를 한 단계로, 나빠지면 되돌림) | 완료 |
| 스킬 (`skills/training-fast-anything/`) | 지도, 완료 정의, 역할별 브리프(설계자·작업자·판정·수리), 용어집 | 완료 |
| 평가 세트 (`evals/projects/`) | 카트폴 PPO, 2D 접촉 PPO, 진자 SAC, 클래스형 PPO, 큰 루프 PPO, 구식 RNG PPO, torch PPO, C++ 정책 경사, JSBSim F-16 | 과제 준비 완료 |

## 실측 (RTX 5070 Ti)

- **전체 흐름:** 카트폴 PPO에서 `tfa go`가 처음부터 끝까지 돌았고, L1·L2·L3 통과, 초당 환경 스텝 19.5k → 335k(17.2배).
- **fta-prof:** 깊은 측정은 `ncu --set full` 17.7~23.5초 → 5.9~9.5초, 커널 시간 차이 1.8~2.5%, 명령어 수 일치. 타임라인은 nsys보다 약 6배 빠르고 차이 0.01~0.67%. 심어 둔 병목 6종을 모두 찾음.
- **적대적 검증기:** 계산 건너뛰기, 정답 캐싱, 보이는 시드에만 맞추기, 환경 사이 누수를 모두 잡음.
- **기반 부품:** 난수 834 GB/s(이론의 93%), 리덕션 811 GB/s(90%), 융합 AdamW 690 GB/s(77%), bf16 행렬곱 101 TFLOP/s, 러너 스텝 6.5 µs·호스트 동기화 0회. 개선할 곳: 큰 융합 MLP(피크의 11%), 큰 배치 PPO 손실(6%).

## 지금 하는 일

`SPEC.md`의 변경 요청 순서대로 진행합니다.

1. **루프가 회차마다 크게 줄이기:** 첫 설계 뒤 측정 → 수리만 돌고, 수리 에이전트가 시간 지도와 kbench로 직접 재며 고칩니다.
2. **측정 연결 마무리:** 카운터 패스, 추적 누락, 임계 경로·넘침 값 충돌 등 측정이 수리 지시까지 빠짐없이 닿게 하기.
3. **증명 넓히기:** cartpole 밖의 평가 프로젝트(`evals/projects/`)로 첫 설계 110배와 루프를 확인.
4. **오류를 잡는다고 증명된 검사:** 변이 검사, 속성 검사, 실패를 테스트로, 계약 준수 관문.

범위: v1은 강화학습 + 시뮬레이션, 단일 GPU. v2는 LLM.

## 문서

- 하네스 명령: `docs/HARNESS.md`
- 측정 도구: `docs/FTA_PROF_CAPABILITIES.md`, `docs/PROFILER_REFERENCES.md`
- 온톨로지 갱신 절차: `tfa onto update --help`, 비어 있는 영역: `docs/ONTOLOGY_GAPS.md`
- 설계 근거: `docs/research/`
- 변경 기록: `CHANGELOG.md`
