# fast-train-anything

## 설치 (Claude Code 플러그인)

비공개 저장소라 GitHub 접근이 먼저 되어 있어야 합니다 (`gh auth login` 후 `gh auth setup-git`, 또는 SSH 키).

```
claude plugin marketplace add juyoung020/fast-train-anything
claude plugin install fast-train-anything@fast-train-anything
```

로컬 폴더에서 바로: `claude plugin marketplace add <이 폴더>` 후 같은 install 명령.

바이너리(`tfa`, `fta-prof`, 주입 DLL `fta_gpu_trace`·`fta_gpu_metrics_inject`·`fta_sanitizer`; `fta-embed`는 `tfa`에 링크됨)는 `<plugin>/dist/`에 들어갑니다.
첫 세션 시작 때 SessionStart 훅이 GitHub 릴리스 `v<버전>`의 미리 빌드한 파일을 받아 오고, 없으면 직접 빌드하라고 알려 줍니다:

```
bash <plugin>/scripts/install.sh      # 릴리스 다운로드, 실패하면 cargo 빌드 (--build-only / --release-only)
tfa doctor                            # CUDA·드라이버·GPU 카운터 권한·TdrDelay·바이너리·임베딩 모델 점검, 실패 항목마다 고치는 법
tfa doctor --fix                      # 임베딩 모델이 없으면 google/embeddinggemma-2 를 ~/models/embeddinggemma-2 로 받음 (hf CLI, Gemma 라이선스 동의 필요)
```

설치 후 `/mcp`에서 다시 연결하면 `tfa` 서버의 `tfa_*` 도구와 `fta-prof` 서버의 `fta_prof_*` 도구가 뜹니다(`.mcp.json`에 둘 다 등록). 스킬은 `fast-train-anything:training-fast-anything`, 명령은 `/fast-train-anything:tfa`.
릴리스 올리기(관리자, OS마다 한 번): `bash scripts/release.sh`.

## 우리가 만드는 것

**fast-train-anything**은 Claude Code 플러그인입니다. GitHub에 비공개 저장소로 올려 두었습니다.

한 줄로 말하면 이렇습니다. **누가 "이 학습 빠르게 해줘"라고 해도, 질문 없이 기존 코드를 Rust와 CUDA 네이티브로 통째로 새로 짜서 프레임워크보다 압도적으로 빠르게 만들고, 결과가 원래와 같다는 것까지 자동으로 증명해 주는 도구**입니다. 초등학생이 시켜도 구글 딥마인드나 딥시크 수준의 최적화가 나와야 한다는 게 목표입니다.

## 핵심 원칙 (사용자가 정한 것)
1. **고치지 않고 새로 짠다.** 기존 코드는 정답을 확인하는 데만 씁니다. MuJoCo 같은 물리 엔진까지 전부 C++/Rust/CUDA로 새로 짭니다.
2. **질문하지 않는다.** 설계 승인도 받지 않고 바로 구현합니다.
3. **측정은 처음 한 번, 끝에 한 번.** 기법을 하나씩 넣어 보며 재지 않습니다. 쓸 수 있는 최적화를 한꺼번에 모두 적용합니다.
4. **병렬로 한 번에 짠다.** 설계 단계에서 모듈 사이 약속(계약서)을 전부 정해 두고, 에이전트 여러 명이 동시에 각자 맡은 모듈을 짭니다.
5. **실패했을 때만 원인을 찾는다.** 정확도는 적응형으로 확인하되, 검증 때문에 진행이 막히지 않게 합니다.

## 우리 측정 도구 `fta-prof` (`tools/`)

모든 걸 측정할 수 있으면서, 측정은 엄청 빠르게 하는 통합 도구 하나입니다.

- **모든 걸 측정합니다.** Nsight Systems·Nsight Compute, CUPTI, HTA, PyTorch Kineto, Perfetto, AMD rocprof, Intel VTune, Tracy, Triton Proton, Google XProf, Meta dynolog, 딥시크 profile-data, NVBit·eBPF 도구, 그리고 CPU 쪽 py-spy, Scalene, samply, perf, bpftrace, Parca/Pyroscope, Windows ETW 도구, coz, magic-trace 같은 도구들이 할 수 있는 분석을 전부 이 도구 하나로 합니다. CPU 병목과 GPU 병목을 모두 봅니다.
- **측정은 몇 초 안에 끝납니다.** 측정 한 번은 기본 60초 상한이고, 값이 안정되면 그 자리에서 멈춥니다. 커널을 반복 실행하는 비싼 정밀 측정은 가장 오래 걸리는 커널 몇 개에만 씁니다. 에이전트가 측정 때문에 30~40분씩 기다리는 일이 없게 합니다.
- **NVIDIA 도구보다 더 나아갑니다.**
  1. 계약서로 커널을 다시 실행하지 않고 이론 상한 대비 %를 계산합니다.
  2. 찾은 병목을 바로 "빠진 기법" 목록으로 바꿔 줍니다.
  3. GPU가 노는 순간 CPU가 무엇을 하고 있었는지 함께 보여 줍니다.
  4. 두 실행 결과를 비교합니다.
  5. 에이전트가 바로 부를 수 있는 MCP 도구와 작은 요약을 제공합니다.
- **정확성 검사도 합니다.** 메모리 범위 초과, 미초기화 읽기, 경쟁 상태를 소스 줄까지 짚습니다. 측정 결과는 SQL 비슷한 질의로 바로 꺼내 볼 수 있고, Perfetto·OpenTelemetry 형식으로도 내보냅니다.
- **전부 우리가 새로 만듭니다.** 기존 도구나 라이브러리는 가져다 쓰지 않고, 무엇을 어떻게 재는지만 배워서 Rust·C·C++·CUDA로 새로 설계합니다. NVIDIA·OS의 공식 API(CUPTI, NVML, ETW, perf_event)만 직접 호출합니다.
- **자주 쓰는 명령.**
  - `fta-prof run -- <cmd>`: 타임라인 측정(기본 60초 상한, 안정되면 멈춤). `--mode deep`은 시간 상위 커널 몇 개만 카운터 재실행 + PC 샘플링: `--skip-launches N`으로 초기화·찬 캐시 실행을 건너뛰고, 결과(`deep/metrics.json`)에 핫 명령(`hot`, `--hot-pcs`, 기본 32)과 소스 줄 합계(`hot_lines`, `--hot-lines`, 기본 20)가 들어가며 보고서에 `hot-line`·`hot-instruction` 항목으로 나옵니다. 루프라인은 FP32 연산과 텐서 파이프 사용률을 함께 봐서 텐서 코어 커널을 `compute(tensor)`로 분류합니다.
  - 오래 도는 학습: `fta-prof launch -- <cmd>`로 GPU 추적을 꺼 둔 채 시작하고, 아무 폴더에서나 `fta-prof attach --pid <pid> --secs 10`으로 창 하나를 켭니다(기록은 사용자별 `%LOCALAPPDATA%\fta-prof\launch` 또는 `~/.cache/fta-prof/launch`). CUPTI는 이미 도는 프로세스에 붙을 수 없어서, `launch`로 띄우지 않은 프로세스에 `attach`하면 시작하자마자 경고하고 CPU + NVML만 잽니다.
- 레퍼런스 조사: `docs/PROFILER_REFERENCES.md`, 기능 체크리스트: `docs/FTA_PROF_CAPABILITIES.md`, 설계: `docs/superpowers/specs/2026-12-12-fta-prof-design.md`

## 플러그인 내부 구성

| 부품 | 역할 | 상태 |
|---|---|---|
| 온톨로지 | 저장소 592개 + 문서 출처 17개(논문·블로그, `source_kind: doc`)에서 모은 기법 1,904개. 저장소 근거는 커밋 고정, 문서 근거는 URL. 기법 이름·분류의 정본은 `ontology/TECHNIQUES.md` | 완료 |
| 카드 배치 (`ontology/cards/placement/`) | 7개 모듈 카드의 기법 4,050건마다 들어갈 자리를 정함: 부품 안, 골격 생성기, 칸 메뉴, 수리 메뉴, 측정·검증 도구, LLM용(v2), 해당 없음(이유 기재) | 완료. `tfa card coverage --placement` PASS: 부품이 실제로 품지 않은 기법은 칸(`slot:`)으로 옮기고 `ontology/cards/parts_backlog.yaml` 에 기록(279건), 칸 종류의 주인 카드가 `none` 으로 뺀 기법은 다른 카드가 그 칸 메뉴에 넣지 못함. 칸 메뉴는 칸당 20개까지(나머지는 검색) |
| 하네스 (`tfa`) | 기록(`baseline`), 하한 계산(`sol`), 계약서 검사, 골격 생성(`native new`), 적대적 검증(`verify`), 이분 탐색(`bisect`), 학습 동등성(`train-eq`), 수리 감사, 린트, 훅, 보고 | 명령별 테스트 통과. 기록기를 PPO 밖(SAC 등)으로 넓히는 중 |
| 네이티브 기반 부품 (`native/fta-core`) | 아레나, 스트림, CUDA Graph, 타일·리덕션·스캔, 난수, 융합 MLP, 융합 AdamW/Muon, PPO 손실, GAE, 작은 행렬, 압축 등과 러너 템플릿(그래프 하나로 스텝 실행, 검증 하니스, replay) | 완료. GPU 테스트 36개 통과. 생성된 골격에 연결됨 |
| 온톨로지 검색 (`tfa onto search`) | 에이전트가 부르는 검색 도구. 기법 id·경로 정확 조회 → EmbeddingGemma 2 벡터 검색. 모델·색인이 없으면 정확 조회 → BM25 단어 검색으로 대신하고 `tfa onto index` 안내. 온톨로지 조각은 파일이 바뀔 때만 다시 읽음(임시 폴더 캐시). 근거를 통째로 주지 않고 짧은 조각 + 출처만 돌려줌. 결과는 기법당 한 줄이고, 기법을 뺀 배치(`none`/`v2`)는 `--include-inactive` 를 줄 때만 나옴. 모델은 로컬 GPU에서 직접 짠 Rust/CUDA로 실행 | 완료 |
| 온톨로지 갱신 (`tfa onto update`) | 저장소 추가·갱신 한 단계: 커밋 고정 fetch → 에이전트용 작업 꾸러미(분석·기법 추출은 에이전트가, 명령은 모델을 부르지 않음) → 근거 검사(경로·심볼이 그 커밋에 실제로 있는지), 옛 id 치환, 새 id 중복(코사인 ≥ 0.88) 거부 → 카탈로그·빌드·카드·배치 → 증분 임베딩 → `validate --strict`·coverage·검색 평가가 안 나빠질 때만 반영, 아니면 통째로 되돌림 | 완료 |
| 스킬 (`skills/training-fast-anything/`) | 44줄 지도 + 완료 정의 + 역할별 브리프(계획·작업·판정·수리) | 완료. 실제 에이전트로 시험 전 |
| 평가 세트 (`evals/projects/`) | 카트폴 PPO, 2D 접촉 PPO, 진자 SAC | 완료 |
| 측정 도구 `fta-prof` | 모든 CPU·GPU 병목을 몇 초 안에 측정하는 통합 도구 | 대부분 완료(체크리스트 `docs/FTA_PROF_CAPABILITIES.md`). CLI와 MCP 서버(`fta-prof mcp`) |

**전체 흐름 실측(v0.3.0):** 카트폴 PPO에서 `tfa go --flow native`가 처음부터 끝까지 동작했고, 검증 L1·L2·L3 통과, 초당 환경 스텝 19.5k → 335k(17.2배). 다른 평가 과제(2D 접촉 PPO, 진자 SAC 등)의 전체 흐름 실측은 아직입니다.

## 지금까지 실측한 것 (RTX 5070 Ti)
- `fta-prof` 깊은 측정: 같은 대상에서 `ncu --set full` 17.7~23.5초 → 우리 5.9~9.5초. 커널 시간은 ncu와 1.8~2.5% 차이, 명령어 수와 SASS 지표는 완전 일치.
- 타임라인 측정: nsys 대비 약 6배 빠름, 결과 차이 0.01~0.67%.
- 일부러 심은 병목 6종(메모리 대역폭, 연산, 뱅크 충돌, 비병합 접근, 낮은 점유율, 레지스터 넘침)을 모두 찾아냄.
- 적대적 검증기: 계산 건너뛰기, 정답 캐싱, 보이는 시드에만 맞추기, 환경 사이 누수를 모두 잡아냄.
- 기반 부품: 난수 생성 834 GB/s(이론의 93%), 리덕션 811 GB/s(90%), 복사 memcpy의 98%, 융합 AdamW 690 GB/s(77%), bf16 행렬곱 101 TFLOP/s, 러너 스텝 6.5 µs·호스트 동기화 0회. 약점: 큰 융합 MLP(피크의 11%), 큰 배치 PPO 손실(6%).
- 카트폴 레퍼런스: 초당 약 2만 환경 스텝. 이 GPU에서 계산한 하한은 이상적 282 µs/스텝, 설계 382 µs/스텝.

## 사용자가 부르면 일어나는 일
1. **해부:** 기존 코드가 무엇을 계산하는지 뽑아냅니다.
2. **첫 측정 한 번:** 속도를 재면서 정답 출력과 난수도 함께 기록합니다.
3. **하한 계산:** 이 GPU에서 실측한 대역폭·연산·지연으로 설계 하한과 이상적 하한을 구합니다. 에이전트에게는 "하한보다 더 빠르게"라고 지시합니다.
4. **설계와 계약서:** 커널 순서, 버퍼, 스트림, 칸 종류를 확정합니다.
5. **모듈 에이전트 동시 구현:** 칸이 있는 모듈마다 한 명씩, 생성된 골격의 커널 칸을 채웁니다. 기법 대부분은 부품과 골격에 이미 들어 있고, 칸 파일 머리에 그 칸의 기법 메뉴와 하한이 적혀 있습니다.
6. **마지막 측정·검증 한 번:**
   - 연산 → 짧은 궤적 → 물리량 순서로 통과하면 완료입니다.
   - 학습 결과 비교는 뒤에서 계속 돌립니다.
7. **실패하면:** 문제를 일으킨 최적화만 이분 탐색으로 찾아 끄고, "검증을 통과한 가장 빠른 판"을 남깁니다.
8. **보고:** 몇 줄로 끝냅니다. 처음 속도, 끝 속도, 두 하한, 검증 통과 여부.

## 구조로 이끄는 방식
규칙을 쌓지 않고, 옳은 길이 가장 쉬운 길이 되게 구조를 만듭니다(근거: `docs/research/how-top-engineers-build.md`).
- 모듈 에이전트는 레퍼런스 코드를 보지 않고 계산 명세와 정답 데이터만 받습니다.
- `tfa native new` 가 빠른 구조(아레나, SoA, 그래프 한 개로 도는 러너)가 박힌 골격을 만들고, 에이전트는 커널 칸만 채웁니다.
- 기법 대부분은 작은 기반 부품 안에 들어 있어 부품을 쓰면 적용되고, 빠진 것은 끝 측정의 SOL 격차가 가리켜 수리합니다.
- 범위 낮추기는 적대적 검증기(출력 센티넬, 문제 크기 고정, 보류 케이스, 상대 허용오차)가 떨어뜨립니다.
- 예외 없는 불변식만 훅으로 지키고, 완료 표시는 `tfa verify` 만 씁니다. 같은 실패가 5번 반복되면 멈추고 수리 담당에게 넘깁니다.
- 속도는 고정 합격선 없이 "하한보다 빠르게"를 지향점으로 주고, 결과는 정직하게 보고합니다. 관문은 정확성 하나입니다.
- 에이전트는 유능하고 믿을 만한 동료로 대합니다. 브리프에는 목표·맥락·완료 정의만 주고, 막는 것은 범위 낮추기와 기존 코드 고치기 습관 두 가지뿐입니다.

## 온톨로지를 에이전트에게 주는 방식
RAG(정해진 파이프라인이 한 번 검색해 붙여 주는 방식)만 쓰지도, 에이전트가 grep 으로만 찾게 하지도 않습니다. 큰 회사들의 구조(Azure 에이전트 검색, Glean, Anthropic 맥락 검색, Cursor)처럼 **에이전트가 검색을 도구로 부르는** 구조입니다(근거: `docs/research/agentic-plus-vector-retrieval.md`). 검색은 정확 조회 → 벡터(EmbeddingGemma 2) 순서입니다.
1. 기법 대부분은 부품·골격·칸 메뉴에 미리 들어가 있어 검색할 필요가 없습니다.
2. 남는 질문은 에이전트가 판단해 도구를 부릅니다. id 를 알면 정확 조회, 모르면 `tfa onto search`.
3. 검색 결과는 짧은 조각과 출처뿐이고, 부족하면 에이전트가 근거를 더 열거나 질의를 바꿔 다시 찾습니다.

## 범위
- v1: 강화학습 + 시뮬레이션, 단일 GPU. 카트폴 PPO로 먼저 검증합니다. v2: LLM.

## 온톨로지 갱신
```
tfa onto update https://github.com/<owner>/<name>[@sha]   # 고정 커밋으로 받아 work/onto-update/<key>/PACKET.md 작성
#   에이전트가 PACKET.md 대로 out/<key>.yaml · out/<key>.md · out/catalog.yaml 작성
tfa onto update                                           # 검사·반영·게이트. 배치가 더 필요하면 PLACE.md 를 쓰고 되돌림
tfa onto update --refresh <owner/name>|all                # 기존 기록을 HEAD 로 다시 고정(바뀐 경우만 꾸러미)
```
실패하면 `ontology/`·생성 문서·쓴 분석 파일을 시작 전 상태로 되돌리므로 온톨로지가 어중간한 상태로 남지 않습니다. 기록은 `work/onto-update/LOG.md`.

## 로드맵: 온톨로지가 아직 비어 있는 큰 영역
v1 목적(Rust 호스트 + CUDA 커널로 RL + 시뮬을 처음부터 다시 짜기) 기준으로 비어 있는 영역. 채울 때는 `tfa onto update` 로 저장소를 넣습니다.
1. **오프폴리시 RL (SAC·TD3·DQN·리플레이)**: 관련 기법이 3건뿐. GPU 상주 SoA 링 리플레이(그래프 안 쓰기 포인터·무작위 gather·에피소드 경계), 합 트리 PER, 높은 UTD·앙상블 크리틱 배치 GEMM, Polyak 타깃 갱신 융합, tanh-가우시안 log-prob 수치 안정, 장치 안 엔트로피 온도 조정. 후보: leanrl, sbx, torchrl, fast-td3, tdmpc2.
2. **Rust ↔ CUDA 시스템 공학**: `build.rs`+`nvcc` 커널별 플래그, `#[repr(C)]` FFI 불변식, Windows WDDM(런치 묶기·TDR 2초 피하기), cuBLASLt 휴리스틱 캐시·아레나 워크스페이스, pinned 메모리와 Drop 안전. 후보: cudarc, cubecl, burn, dfdx, NVIDIA 공식 샘플.
3. **관절 강체·접촉 GPU 물리의 구현 패턴**: ABA/CRBA/RNEA 병렬화 선택, 광역 충돌(SAP·LBVH·공간 해시), 분기 없는 협역(GJK/EPA·SAT·SDF), 접촉 솔버(PGS·TGS·XPBD·ADMM·Newton)의 워프 협동 구현·웜스타트. 후보: mujoco_warp·newton·Genesis·brax·warp 심층 재추출.
4. **관측·행동·정책 구조**: 픽셀 관측(uint8 정규화 융합·프레임 스택·NHWC 합성곱), 순환 정책의 `done` 마스크 은닉상태·청크 BPTT, 장치 안 행동 샘플링(Gumbel-Max·역CDF), 병렬 Welford 정규화. 후보: PufferLib, SampleFactory, EnvPool, IsaacLab.
5. **`slot:loss`(1개)·`slot:scan`(8개) 메뉴**: PPO/SAC 손실·기울기 한 패스 융합, `done` 경계 포함 병렬 스캔 GAE·n-step 리턴.

구조 과제(이번에 하지 않음): 기법 80%가 저장소 1곳에만 나오는 단일 사례이고 임베딩 코사인 ≥ 0.88 인 미병합 중복 후보가 약 50쌍, 기법마다 `semantics`(수치 동등 여부)·`tier` 속성이 아직 없음. 7개 카드 배치를 기법당 정본 배치 하나로 합치는 일과 `cardbuild.rs` 규칙의 파일 분리도 남아 있음.
