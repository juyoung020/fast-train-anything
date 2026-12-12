# fast-train-anything 온톨로지 독립 검토 보고서

- 검토 일시: 2026-12-13
- 검토 대상: `ontology/` (저장소 기록 609개, 기법 1,903+1개, 모듈 카드 7장·배치 4,050건, 벡터 색인 9,553청크), `analyses/` (632개), 관련 빌드·검증·생성 코드 (`harness/src/`, `native/fta-core/parts/`, `tools/fta-prof/src/techniques.rs`, `work/`)
- 검토 방법: 스키마·빌드·배치·검색 파이프라인 코드 정독, 전수 정량 검사(609개 YAML · 1,903개 기법 MD · 4,050건 배치 · `embeddings.bin` 768차원 코사인 유사도 전수 분석), `dist/tfa.exe` 읽기 전용 실행(`validate`, `card coverage`, `onto search`), 저장소 기록·기법 문서·생성된 `.cu` 슬롯 파일 표본 직접 열람.

---

## 1. 총평

### 핵심 판단
원천 자료 자체의 잠재력은 높다. `PufferAI/PufferLib`, `google-deepmind/mujoco_warp`, `vwxyzjn/cleanrl` 등 핵심 저장소 기록에는 실제 CUDA/Warp/JAX 커널 발췌와 구체적 함정(`pitfalls`)이 잘 담겨 있고, `ALIASES.md`(175건 병합)와 로컬 EmbeddingGemma-2 벡터 색인(`tfa onto search`)의 기본 방향도 합리적이다.

그러나 **현재 온톨로지는 "광범위한 연구 아카이브(수집 단계)"와 "에이전트가 Rust+CUDA 코드를 처음부터 새로 짤 때 소비하는 실행 지식(실행 단계)"을 분리하지 않은 채 그대로 직결**해 놓아, 실제 플러그인 실행 경로에서 심각한 구조적 고장이 발생하고 있다. 특히 문서상 "완료·0 오류"로 간주된 부분에서 실제로는 **검증 실패(`tfa card coverage --placement` 291건 FAIL), 슬롯 메뉴 160줄 오염, 대표 기법명 99.7% 왜곡, 깨진 근거 URL 120건**이 그대로 남아 있다.

### 전수 점검 핵심 지표

| 항목 | 실측 수치 | 비고 |
|---|---|---|
| 저장소 기록 / 분석 문서 | 609개 / 632개 | `analyses/` 누락 8건, `repos/` 누락 31건 (`ref__*` 불일치) |
| 기법 수 (`TECHNIQUES.md` / `index.json`) | 1,904개 / 1,903개 | 고아 1건: `kernel-attribute-dump` |
| 단일 저장소(싱글톤) 기법 | **1,531 / 1,903 (80.5%)** | 재사용 수렴 부족, 중복·초세분화 혼재 |
| 다중 저장소 기법의 대표 제목 왜곡 | **371 / 372 (99.7%)** | `BTreeMap::max_by_key` 동률로 UTF-8 마지막 문장 채택 |
| 기법 사례 `effect: null` / `excerpt` 누락 | **90.5%** (2,707/2,991) / **42.0%** (1,257/2,991) | 정량 효과 근거 대부분 부재 |
| 가짜 커밋(`0000...`) / 깨진 이중 URL | 17개 파일(81사례) / **120개 링크** | `tfa validate --strict`가 오류 0건으로 통과시킴 |
| 문서(README/docs) 전용 근거 사례 | **247 / 2,991 (8.3%)** | 실제 소스코드 근거 없음 |
| v1 활성 기법 / 비활성(`none`+`v2`) | 831개 (43.6%) / **1,073개 (56.4%)** | 4,050건 배치 중 53.4%(2,163건)가 `none` |
| `tfa card coverage --placement` 결과 | **FAIL (`not embedded 291`)** | `README.md`의 "빠짐·충돌 0 확인"과 상충 |
| `slot:*` 메뉴 불균형 & 빈 `note` 비율 | `integrator` **160개** vs `loss` **0개** / 빈 `note` **88.0%** | 실제 생성 `.cu` 파일 상단이 161줄 잡음으로 도배 |
| 벡터 색인(`embeddings.bin`) 비활성 청크 | **2,408 / 9,553 (25.2%)** | `none`/`v2` 카드 배치가 검색 결과에 노출 |

---

## 2. 발견된 문제 (심각도 순)

### [P0-1] `part:*`·`generator:*` 배치와 실제 구현 간 대규모 괴리 — `tfa card coverage --placement` 현재 FAIL

- **근거 파일**
  - `ontology/cards/placement/*.yaml` (7개 파일)
  - `native/fta-core/parts/*.yaml` (22개 파일, 특히 `native/fta-core/parts/smem_pages.yaml`, `fused_mlp.yaml`, `async_io.yaml`, `arena.yaml`, `reduce.yaml`)
  - `harness/src/card_coverage.rs:130-138`, `harness/src/codegen.rs:150-160`
  - `README.md:60`, `README.md:75`
- **실측 결과**
  - `dist/tfa.exe card coverage --placement` 실행 결과:
    `placement: FAIL 4050 ids placed over 7 cards; unplaced 0, extra 0, dup 0, bad word 0, not embedded 291, cross-card conflicts 0`
  - 고유 `(part, technique)` 쌍 319건 중 **194건이 `native/fta-core/parts/<name>.yaml`의 `embeds`에 없다**:
    - `part:fused_mlp`: `embeds` 11건 vs 배치 49건 (**38건 누락** — 배치표에는 `cp.async` 다단 파이프라인, 레지스터 블록 마이크로커널, 공유메모리 이중 버퍼링, 프롤로그/에필로그 융합이 들어 있다고 적혀 있으나, 실제 `fused_mlp.yaml`에는 없고 `README.md:75`도 큰 융합 MLP가 피크의 11%임을 약점으로 인정).
    - `part:async_io`: `embeds` 14건 vs 배치 50건 (**36건 누락**).
    - `part:reduce`: `embeds` 15건 vs 배치 30건 (**15건 누락**).
    - `part:arena`: `embeds` 7건 vs 배치 21건 (**14건 누락**).
    - `part:gemm_lt`: `embeds` 7건 vs 배치 20건 (**13건 누락**).
    - `part:verify_harness`: `embeds` 5건 vs 배치 17건 (**12건 누락**).
    - **`part:smem_pages`**: `native/fta-core/parts/smem_pages.yaml`에 **`api: "(not built)"`, `embeds: []`**로 아예 미구현인데, `obs`/`policy`/`runner` 배치표는 `warp-role-specialization`, `multistage-async-copy-pipeline`, `smem-double-buffering` 등 7개 기법(8행)을 `part:smem_pages`에 배치했다.
  - **`generator:*` 쪽에도 동일한 허위 배치가 존재**한다(`card_coverage.rs`가 `generator:*`는 실제 구현 여부를 검사하지 않음):
    - `algo.yaml`은 `liveness-buffer-reuse`를 `generator:arena_once`에 배치("contract buffer lifetimes in step order")했으나, `harness/src/codegen.rs:150-160`의 `layout()`은 버퍼 수명 분석·앨리어싱 없이 단순 순차 오프셋 누적(`off += bytes.div_ceil(ALIGN) * ALIGN`)만 수행한다.
    - `algo.yaml`은 `jax-ring-replay-buffer`를 `generator:soa_buffers`에, `obs.yaml`은 `generator:single_graph`에 배치했으나 `codegen.rs`는 리플레이 링 버퍼나 장치 쓰기 포인터를 생성하지 않는다.
    - `datapath.yaml`은 `eager-npz-weight-preload`, `static-args-recompile-guard`, `runtime-jit-shape-specialized-kernel`, `compile-time-conformance-check` 등을 모두 `generator:soa_buffers`에 몰아넣었다.
- **위험성**
  - 플러그인의 핵심 설계는 "기법 대부분이 부품·골격 안에 이미 들어 있어 워커가 몰라도 된다"는 것이다(`README.md:94`, `README.md:102`). 실제로는 구현되지 않은 기법이 `part:*`/`generator:*`로 처리되면서 **슬롯 메뉴와 수리 후보에서 조용히 사라지는(silent drop)** 최악의 사각지대가 생긴다.

---

### [P0-2] 슬롯 메뉴 폭발(160개)·소유 카드 거부 기법의 교차 누수·핵심 RL 슬롯 공백

- **근거 파일**
  - 실제 생성된 슬롯 파일: `work/h1/cartpole_ppo/.tfa/wt/algo/sim/kernels/sim_step.cu:28-189`, `work/h1/cartpole_ppo/.tfa/wt/algo/algo/kernels/ppo_loss.cu:34`
  - 메뉴 조립 코드: `harness/src/native_new.rs:59-89`, `harness/src/codegen.rs:720-724`
  - 충돌 검사 코드: `harness/src/card_coverage.rs:147-166`
  - `ontology/cards/vocab.yaml:63-65`, `ontology/cards/placement/sim.yaml:60`, `sim.yaml:89-90`
- **실측 결과**
  - 12개 `slot_kinds`별 메뉴 크기(모든 해당 `.cu` 파일 상단에 그대로 주입):
    - `slot:integrator`: **160개** (`algo` 73, `sim` 50, `obs` 49, `runner` 18, `verify` 15, `datapath` 11의 합집합)
    - `slot:solve`: **71개** (`sim` 71)
    - `slot:observe`: **53개**
    - `slot:contact`: **40개**
    - `slot:reset`: **39개**
    - `slot:elementwise`: 20개 / `slot:mlp`: 19개 / `slot:optimizer`: 17개 / `slot:reduction`: 14개 / `slot:io`: 7개
    - **`slot:scan`: 1개** (`datapath.yaml`의 `vectorized-segment-id` 단 1건)
    - **`slot:loss`: 0개** (PPO/SAC 등 RL 핵심 손실 슬롯이 완전히 비어 있음)
  - 실제 카트폴 `sim_step.cu:28-189`을 열어 보면 4변수 Euler 스텝을 짜야 하는 워커에게 **161줄의 메뉴 주석**이 붙어 있으며, 그 안에는 다음과 같은 무관·금지 항목이 대량 섞여 있다:
    - 연소 화학평형 (`log-space-damped-newton`, 39행), CFD 질량유량 (`residual-check-after-bracket-solve`, 44행), NASA Fortran 열역학 다항식 (`horner-elemental-thermo-fit`, 146행), 항공 XML→Python 변환 (`daveml-to-code`, 143행), 2D 익형 폴라 (`coarse-re-grid-polar-interp`, 104행; `precomputed-airfoil-maps`, 120행), LLM 토큰 Sinkhorn (`register-resident-sinkhorn`, 123행), Julia `StaticArrays` (`static-array-gpu-kernel-solve`, 129행), Numba (`megakernel-whole-solve`, 174행).
    - **미분가능 시뮬/AD 기법 16종** (`activation-checkpoint-primitive`, `remat-policy`, `implicit-function-ad`, `analytical-rbd-derivatives`, `gpu-kernel-ad-enzyme` 등, 47~84행): `ontology/cards/vocab.yaml:65`가 "v1 has no differentiable simulation"이라고 못 박았고 `sim.yaml:60`도 `none`으로 기각했는데 `algo.yaml`이 `slot:integrator`에 배치해 전부 살아 돌아왔다.
  - **구조적 원인**: `native_new.rs:74-86`은 7개 `placement/*.yaml`에서 `Place::Slot(kind)`를 **단순 합집합**으로 모으고, `card_coverage.rs:147-166`은 `v2` 충돌과 `harness:*` 불일치만 차단한다. 그 결과 **소유 모듈 카드가 `none`으로 명시 기각한 기법이 타 카드를 통해 소유자의 슬롯 메뉴로 누수된 쌍이 70건**(중 **61건이 `slot:integrator`**, `sim.yaml` 기준 `none`인데 타 카드에서 `slot:*`에 들어간 기법 총 **77건**) 발생했다.
  - 또한 **31개 기법**은 한 카드에서는 `part:*`(부품 내장), 다른 카드에서는 `slot:*`(워커 직접 구현)으로 모순 배치되어 있다(예: `bitmask-ffs-compaction`은 `sim: part:compact`, `obs: slot:observe`, `datapath: slot:reset`, `runner: slot:elementwise` 4갈래 분열; `k-split-intra-block-reduce`는 `sim/obs/datapath: part:fused_mlp`, `policy: slot:mlp`).
- **위험성**
  - 워커 에이전트는 매 `.cu` 파일마다 100~160줄의 무관한 메뉴를 읽느라 컨텍스트와 주의력을 소모하고, `coarse-re-grid-polar-interp`처럼 레퍼런스 수치 동등성을 깨뜨리는 근사 기법까지 제안받는다. 반면 정작 필요한 `loss`·`scan` 슬롯은 0~1개로 사실상 메뉴가 없다.

---

### [P0-3] 대표 기법명 99.7% 왜곡 (`aggregate.rs` 동률 버그) + 슬롯 메뉴 빈 `note` 88% 연쇄 피해

- **근거 파일**
  - `harness/src/aggregate.rs:23-36` (`top(&self.names)`, `top(&self.categories)`)
  - `ontology/TECHNIQUES.md:1-40` (원래의 깔끔한 정본 한 줄 이름 보유)
  - `ontology/techniques/cuda-graph-capture.md:1-7`, `ontology/index.json`
  - `harness/src/native_new.rs:79`, `harness/src/onto_search.rs:90-91`, `harness/src/cardbuild.rs:167`
- **실측 결과**
  - `ontology/TECHNIQUES.md`에는 이미 간결한 대표 이름이 있다(예: `cuda-graph-capture` → `스텝 커널 묶음 녹화·재생`, 32행).
  - 그런데 `aggregate.rs`는 `TECHNIQUES.md`의 이름을 쓰지 않고, `repos/*.yaml` 각 사례의 `name` 빈도를 `BTreeMap<String, usize>`에 쌓아 `max_by_key`로 고른다.
  - 분석 에이전트들이 저장소마다 `name` 칸에 기법 이름이 아니라 **해당 저장소 특화 구현 요약 문장**(중앙값 길이 54자, 60자 초과 709개, 최대 157자)을 각기 다르게 적었기 때문에, **2개 이상 저장소에서 쓰인 372개 기법 중 371개(99.7%)가 모든 후보의 득표수가 1인 완전 동률**이다.
  - Rust의 `Iterator::max_by_key`는 동률 시 **마지막 원소**를 반환하므로, **`BTreeMap`에서 UTF-8 사전순 맨 끝(주로 'ㅎ'/'ㅊ'/'ㅍ' 등으로 시작하는) 저장소 특화 문장이 대표 제목이 된다**:
    - `cuda-graph-capture` (27개 저장소): `# 학습 스텝의 순전파+역전파만 CUDA 그래프로 캡처, 클리핑·optimizer.step 은 그래프 밖` — 플러그인의 단일 그래프 철학과 정반대 문장이 제목으로 등극.
    - `reference-parity-test` (17개): `# 참조 백엔드(MATLAB)와 고속 실행 백엔드(Simulink) 간 58개 연속·이산 신호 전체 동등성 검증`
    - `vmap-batching` (15개): `# 함수형 환경(FuncEnv)의 transition·reward·observation 을 jax.vmap 으로 벡터화`
    - `solver-warm-start` (13개): `# 장벽 초기값 mu_init 을 낮춰 좋은 초기 추정에서 출발`
    - `lazy-auxiliary-compute` (12개): `# 필요 없으면 이상점(ideal point) 계산을 끈다`
    - `openmp-matrix-free-stencil`: `C++ 유한체적 A·x(내부+경계 잔차)를` (조사에서 문장 절단, `sim_step.cu:155`에 그대로 노출).
  - **동일 버그가 `category()`에도 발생**: 121개 기법이 저장소 간 `category` 불일치를 보이며, 그중 **55개가 완전 동률**이라 알파벳 끝 분류가 임의 채택된다(예: `decision-variable-scaling`은 `convergence-control: 2` vs `problem-structure: 2`).
  - **연쇄 피해**: `slot:*` 배치 600행 중 **528행(88.0%)의 `note`가 비어 있어**(`contact` 55/55, `solve` 71/71, `reduction` 18/18, `reset` 70/72, `observe` 87/92, `integrator` 182/216), `native_new.rs:79`가 이 왜곡된 `index.json` 제목을 그대로 `.cu` 슬롯 메뉴에 꽂는다. 또한 `onto_search.rs:90-91`이 이를 EmbeddingGemma-2의 `title:`로 임베딩하고, `cardbuild.rs:188`의 `v2` 정규식도 이 오염된 제목을 검사한다.

---

### [P1-1] 출처 커밋 고정 전제 붕괴 — 가짜 `0000...` 커밋 17건, 깨진 이중 URL 120건, 분석문서 깨진 링크 8건, 문서 전용 근거 247건

- **근거 파일**
  - 가짜 커밋: `ontology/repos/ref__alibaba.yaml:3`, `ref__deepseek.yaml:3`, `ref__google.yaml:3` 등 `ref__*.yaml` 17개 전체
  - 깨진 이중 URL 생성 코드: `harness/src/model.rs:179-182` (`blob_url`), `harness/src/onto_search.rs:154`, `work/EXPAND_BRIEF.md:11`
  - 실제 깨진 기법 문서 표본: `ontology/techniques/activation-compression.md:9-11`, `ontology/techniques/async-checkpoint-writer.md`, `ontology/techniques/bf16-autocast-no-scaler.md`
  - 검증기 구멍: `harness/src/validate.rs:40-43`, `validate.rs:87-89`
  - 문서 전용 근거 표본: `ontology/repos/alibaba__Pai-Megatron-Patch.yaml:16-33`, `AI-Hypercomputer__maxtext.yaml`, `anomalyco__rune.yaml:45-60`
- **실측 결과**
  1. **가짜 커밋 17개 파일(기법 81건)**: `ref__*.yaml` 17개 전부가 `commit: 0000000000000000000000000000000000000000`을 넣었다. 심지어 15개는 YAML 따옴표가 없어(`ref__alibaba.yaml:3`) PyYAML 등 표준 파서에서는 정수 `0`으로 읽힌다. 그럼에도 `tfa validate --strict`는 `serde_yaml`이 문자열 40-hex로 읽는 점만 검사해 **`errors: 0`**으로 통과시킨다.
  2. **깨진 이중 URL 120건**: `work/EXPAND_BRIEF.md:11`이 외부 웹 문서·논문 URL을 `evidence[].path`에 직접 적으라고 지시했는데, `model.rs:179-182`와 `onto_search.rs:154`가 `path`의 URL 여부를 검사하지 않고 `https://github.com/{repo}/blob/{commit}/{path}`에 그대로 붙여 다음과 같은 404 링크 120개를 양산했다:
     - `https://github.com/ref/openai/blob/0000000000000000000000000000000000000000/https://openai.com/index/techniques-for-training-large-neural-networks/` (`activation-compression.md:11`)
     - `https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/https://arxiv.org/abs/2408.14158` (`async-checkpoint-writer.md`)
     - `https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html` (`bf16-autocast-no-scaler.md`)
  3. **`repos/` ↔ `analyses/` 불일치**: `ref__anthropic`, `ref__characterai`, `ref__huggingface`, `ref__meta`, `ref__microsoft`, `ref__nvidia`, `ref__openai`, `ref__thinkingmachines` **8개 저장소 기록은 대응 `analyses/ref__*.md`가 없어**(`tfa validate --strict` 경고 8건) 기법 문서의 `../../analyses/ref__openai.md` 링크가 깨진다. 반대로 `analyses/`에만 있고 `repos/`에 없는 파일이 31개(`ref__deepseek-grpo.md`, `ref__cuda-best-practices.md` 등)다.
  4. **근거 품질 편차**:
     - 전체 2,991건 사례 중 **247건(8.3%)이 `README.md`, `docs/*.md`, `SKILL.md`, `changelog/*.md` 등 문서만 근거로 제시**하며 실제 구현 코드 경로가 없다(예: `alibaba__Pai-Megatron-Patch.yaml`의 `cpu-offload-optimizer`, `activation-checkpoint-cpu-offload`, `expert-tensor-parallel-decoupled`는 모두 README 셸 변수 주석만 인용).
     - `evidence[].symbol` 4,108건 중 **356건(8.7%)이 코드 심볼이 아니라 한국어 서술**(`설계 문서`, `패킹 형식 설명`, `GNSF 적분기`, `*.in.c 템플릿`)이며, 237건은 80자를 넘는 장문이다.
     - `excerpt` 누락 **42.0%(1,257/2,991)**, `pitfalls` 누락 **26.1%(780/2,991)**, `effect: null` **90.5%(2,707/2,991)**, `speed_claims` 289건 중 하드웨어 `unknown` **33.2%(96건)**·정밀도 `unknown` **33.6%(97건)**. 즉 "이 기법이 어느 조건에서 실제로 얼마나 빨라졌는가"에 대한 정량 근거가 10건 중 9건에서 비어 있다.

---

### [P1-2] 극심한 파편화(싱글톤 80.5%) · 미병합 중복 · 추상도 불균형 · 정합성 전제(Semantics) 미구분

- **근거 파일**
  - `ontology/techniques/kpls-reduced-kriging.md` vs `ontology/techniques/pls-projected-kriging.md`
  - `ontology/techniques/num-nodes-diagonal-partials.md` vs `ontology/techniques/vectorized-ode-all-nodes.md`
  - `ontology/techniques/l1-no-allocate-streaming-load.md` vs `ontology/techniques/streaming-no-allocate-access.md` vs `ontology/techniques/cache-hint-loads.md`
  - `ontology/techniques/tight-feedback-loop-first.md`, `ontology/repos/ref__alibaba.yaml:21-30`, `ontology/repos/vwxyzjn__cleanrl.yaml:93-100`
  - `ontology/search/embeddings.bin` (768차원 임베딩 전수 코사인 분석)
- **실측 결과**
  1. **싱글톤 80.5% (1,531 / 1,903)**: 10개 이상 저장소에서 확인된 핵심 기법은 24개(1.3%)뿐이고, 5개 중 4개는 저장소 1곳의 고유 구현을 기법 ID로 박제한 상태다. 이는 `work/AGENT_BRIEF.md` 방식의 병렬 에이전트 ~30명이 각자 `new: true`로 새 ID를 만들어 낸 구조적 결과다.
  2. **임베딩 전수 검사로 확인된 명백한 미병합 중복** (코사인 ≥ 0.88: 51쌍, ≥ 0.85: 626쌍):
     - `kpls-reduced-kriging` ↔ `pls-projected-kriging` (0.9254): 두 파일 모두 KPLS로 크리깅 하이퍼파라미터를 `d → n_comp` 축소하는 완전 동일 기법.
     - `num-nodes-diagonal-partials` ↔ `vectorized-ode-all-nodes` (0.9195): 둘 다 OpenMDAO ODE 컴포넌트의 `num_nodes` 벡터화 + `rows=cols=arange` 대각 희소 야코비안 선언.
     - `l1-no-allocate-streaming-load` ↔ `streaming-no-allocate-access` (0.9145) ↔ `cache-hint-loads` (0.8824): 모두 `ld.global...L1::no_allocate` / `ld.cg` 비시간적 적재.
     - `l2-evict-first-streaming-loads` ↔ `tma-cache-hint-evict-first` (0.8935): 둘 다 `evict_first` L2 힌트.
     - `acv-multifidelity-allocation` ↔ `multifidelity-sample-allocation` (0.9080).
     - `alm-penalty-tolerance-schedule` ↔ `bcl-tolerance-schedule` (0.8957).
     - `bf16-autocast-inference` / `bf16-autocast-no-scaler` / `amp-dtype-per-device` / `low-precision-training` (0.885~0.892, 4중 분열).
     - `sim-clock-scaling` ↔ `steppable-clock-lockstep` (0.8905), `multirate-sensor-update` ↔ `multirate-subsampled-update` (0.8899), `offline-memory-plan` ↔ `static-memory-arena-planning` (0.8841), `in-memory-restart-and-breakpoint-persist` ↔ `shm-checkpoint-async-persist` (0.8833), `fused-optimizer-kernel` ↔ `multi-tensor-fused-optimizer-step` (0.9010).
  3. **추상도(Granularity) 양극단**:
     - *너무 일반적/포괄적*: `kernel-fusion`, `low-precision-training`, `cuda-graph-capture`, `tight-feedback-loop-first`("고치기 전에 빠른 피드백 루프 만들기" — 일반 소프트웨어 공학 격언).
     - *너무 지엽적/특정 라이브러리·도메인 종속*: `casadi-jit-helper-functions`, `analytic-gradient-for-scipy`, `numba-jitclass-scalar-unpack`, `torch-batched-linear-env`, `daveml-to-code`, `horner-elemental-thermo-fit`.
  4. **수치 동등성(Semantics-Preserving) 여부 미구분**:
     - `fast-train-anything`은 레퍼런스 계산과 L1~L3 수치 동등성을 지키는 것이 유일한 관문(`README.md:97`)이다.
     - 그런데 스키마에 `semantics`(예: `bit-exact` / `tol-preserving` / `approx-numerics` / `algorithm-changing`) 속성이 없어, **실제 구현 고속화 기법**과 **모델/알고리즘 자체를 바꾸는 기법**(예: `on-policy-distillation-cheaper-than-rl`, `layernorm-pqn-no-replay`, `grpo-group-baseline`, 대리모델 치환, 거친 격자 보간, HPO/설계최적화)이 같은 평면에 섞여 있다. 배치 단계에서 에이전트들이 임의로 일부만 `none`으로 거르다 보니 `sim.yaml`과 `algo.yaml`의 기준이 엇갈렸다.

---

### [P1-3] 말뭉치 구성 왜곡(v1 활성 43.6%), 자동 카드 분류기 오탐(~60%), 벡터 검색(`tfa onto search`) 구조 결함

- **근거 파일**
  - `ontology/repos/*.yaml`, `ontology/cards/card_map.yaml`, `ontology/cards/placement/*.yaml`
  - `harness/src/cardbuild.rs:17-58`
  - `harness/src/onto_search.rs:158-173`, `onto_search.rs:394-480`, `onto_search.rs:482-531`, `onto_search.rs:562-571`
  - `harness/src/mcp.rs:31`, `mcp.rs:280`
- **실측 결과**
  1. **목적 대비 저장소·기법 편향**:
     - 609개 저장소 중 RL·시뮬 도메인(`rl-env`, `rl-algorithm`, `rl-system`, `physics-engine`, `gpu-simulation`, `robotics`)을 하나라도 가진 저장소는 **114개(18.7%)**에 불과하다.
     - 반면 v2 영역인 LLM 도메인 저장소가 **163개(26.8%)**, RL·시뮬·GPU·LLM 어디에도 속하지 않는 저장소가 **179개(29.4% — 항공/드론/CAD 전용 101개 + 개발도구·문서·스킬 전용 20개 포함)**다.
     - 결과적으로 1,904개 기법 중 **840개(44.1%)가 모든 v1 카드에서 `none`**, 233개(12.2%)가 `v2` 전용으로 탈락해 **실제 v1에 쓰이는 기법은 831개(43.6%)뿐**이다. 반대로 `relevance: none` 저장소에서만 나온 11개 기법(`mattpocock/skills`의 `tight-feedback-loop-first`, `anomalyco/rune`의 `exact-count-budget-guard`, `altnautica/ADOSMissionControlGCS`의 `fixed-capacity-ring-buffer-nearest` 등)은 v1 활성으로 남아 있다.
  2. **카드 자동 배정기(`cardbuild.rs`)의 과잉 할당**:
     - 카테고리 기본 다중 배정 + 영·한 정규식 키워드(`KW`) 가산 방식 때문에 1,346개(70.7%)가 2~5개 모듈 카드에 중복 배정되어 총 4,050건으로 부풀었다.
     - 최종 배치 결과 `policy` 카드의 **73.0%**(none 61.9% + v2 11.2%), `sim` 카드의 **62.5%**, `runner` 카드의 **64.3%**, `algo` 카드의 **63.7%**가 해당 모듈에 불필요한 오탐이었다.
  3. **`tfa onto search`의 4가지 결함 (실제 CLI 실행 확인)**:
     - **비활성(`none`/`v2`) 청크의 검색 오염**: `onto_search.rs:159-173`이 `placement/*.yaml`의 모든 4,050건을 그대로 색인해 **전체 9,553청크 중 2,408청크(25.2%)가 `none`/`v2` 배치 청크**다. 실제 `tfa onto search --k 8 "오프폴리시 리플레이 버퍼 GPU 상주"` 실행 시 7위에 `[card] flat-comm-buffer-views#obs — obs card → none`이 노출된다.
     - **기법 단위 중복 제거 부재**: `eval()`(`onto_search.rs:562-571`)은 평가 지표 계산 시 `tech`별 첫 등장만 남기지만, 실제 에이전트가 호출하는 `search()`(`onto_search.rs:500-509`)는 중복 제거를 하지 않는다. 실제 `"SAC replay buffer GPU"` 검색 시 **상위 5건 중 4건이 `jax-ring-replay-buffer` 1개 기법**(`evidence` + `card#algo` + `card#obs` + `technique`)으로 도배되었고, `"cuda-graph-capture"` 검색 시 상위 8건 전체가 같은 기법 1개로 채워졌다.
     - **어휘 폴백 제거 및 `exact` 한계**: `onto_search.rs:10-14`에서 BM25를 아예 제거했기 때문에 임베딩 모델(`~/models/embeddinggemma-2`, Gemma 라이선스 동의 필요)이 없는 환경에서는 `exact`만 작동하는데, `exact()`(`437-461행`)는 공백 분할 토큰이 전체 기법 ID와 완전 일치할 때만 매칭되어 자연어 질의·부분 ID·`ALIASES.md` 옛 ID 모두 0건을 반환한다.
     - **호출당 ~3초 지연**: `Searcher::open()`이 매 호출마다 609개 YAML + 1,903개 MD + 7개 배치 YAML을 디스크에서 재파싱해 청크 9,553개를 재구성하고 `embeddings.bin`과 모델 가중치를 CPU에 다시 올린다(실측 2.59~3.08초/질의). MCP 서버(`harness/src/mcp.rs`)도 상주 캐시 없이 매번 실행한다.

---

### [P2-1] 스키마·어휘·문서·검증기 간 5중 드리프트 (Single Source of Truth 부재)

- **근거 파일**
  - `ontology/SCHEMA.md:54-90` vs `ontology/vocab.yaml:1-7`
  - `ontology/PILLARS.yaml:1-72`
  - `ontology/TECHNIQUES.md:2`, `TECHNIQUES.md:8` vs `harness/src/aggregate.rs:68-322`
  - `harness/src/mcp.rs:280`
- **실측 결과**
  - `vocab.yaml:1`은 `(SCHEMA.md 와 같은 목록)`이라고 명시하지만, 실제로 `SCHEMA.md`는 **분류 26개(28 vs 54), 도메인 16개(43 vs 59), 병목 16개(26 vs 42), 정밀도 `int8`**가 빠진 구버전이다. 새 분석 에이전트가 `SCHEMA.md`만 보고 작성하면 새 어휘 절반을 못 쓴다.
  - `PILLARS.yaml`은 54개 분류 중 핵심 분류인 **`jit-compilation`을 통째로 누락**했고, 병목 5개(`correctness-risk`, `ill-conditioning`, `iteration-count`, `memory-roundtrip`, `python-overhead`)도 빠져 있다.
  - `TECHNIQUES.md:2`는 `tfa build가 여기 병합`한다고 안내하지만 `aggregate.rs`는 `TECHNIQUES.md`를 읽기만 하고 쓰지 않는다. `kernel-attribute-dump`는 `TECHNIQUES.md:8`과 `card_map.yaml`·`verify.yaml`에는 존재하나 어떤 `repos/*.yaml`에도 없어 `index.json`·`ontology/techniques/`에 없는 고아로 남아 있다.
  - `placement/*.yaml` 7개 파일 간 작성 언어(영어/한국어)와 노트 스타일이 뒤섞여 있다(`obs.yaml`은 한국어, `sim.yaml`/`policy.yaml`/`algo.yaml`은 영어, `datapath.yaml`은 영어).
  - `harness/src/mcp.rs:280`의 MCP 서버 `instructions`가 여전히 구버전 패치 루프(`tfa_profile -> tfa_plan -> tfa_init/tfa_record -> tfa_diff -> tfa_gate -> tfa_bench -> tfa_enable`)를 안내하며, 실제 네이티브 재작성 흐름이나 `tfa_onto_search`를 언급하지 않는다.

---

### [P2-2] 목적(Rust+CUDA로 RL+시뮬 처음부터 재작성) 대비 빠진 큰 영역

`README.md:107`이 명시한 v1 범위(**단일 GPU, RL + 시뮬레이션, Rust 호스트 + CUDA C++ 커널, 물리 엔진 포함**) 기준으로 현재 1,903개 기법의 분포를 점검하면 다음 5개 핵심 영역이 크게 비어 있다.

1. **Off-Policy RL (SAC · TD3 · DQN · Replay Buffer) — 전수 검색 단 3건**
   - 평가 세트에 `evals/projects/pendulum_sac/`이 포함되어 있고 `README.md:61`도 SAC 지원을 명시했지만, 온톨로지 내 off-policy 관련 기법은 `async-rollout-off-policy`, `jax-ring-replay-buffer`, `parallel-collect-train-threads` **3건뿐**이다.
   - **누락 핵심 기법**: GPU 상주 SoA 원형 리플레이 버퍼(CUDA Graph 캡처 가능한 장치 쓰기 포인터·배치 무작위 인덱스 gather·에피소드 경계 마스킹), GPU 병렬 세그먼트 트리 / 합 트리 기반 Prioritized Experience Replay(PER), 고 UTD(Update-to-Data) 비율 / 앙상블 크리틱(Twin Q · REDQ · DroQ)의 배치 GEMM(`batched_matmul`), 융합 Polyak/EMA 타깃 네트워크 갱신(AdamW와 1패스 융합), SAC `tanh`-Gaussian 재매개변수화 수치 안정 log-prob(`log(1 - tanh²(u))`의 `softplus` 변형) 및 호스트 동기화 없는 장치 내 엔트로피 온도 $\alpha$ 자동 조정.
2. **Rust ↔ CUDA 네이티브 시스템 엔지니어링 — 사실상 공백**
   - `cuda-device-rust-nvptx-link` 1건 외에, 실제로 Rust 호스트 + CUDA C++ 커널을 처음부터 조립할 때 부딪히는 핵심 기법이 거의 없다.
   - **누락 핵심 기법**: `build.rs` + `nvcc` 커널 단위 컴파일 플래그 분리(`-maxrregcount`, `-rdc=true`/`-dlto`, 검증용 `--fmad=false` vs 릴리스 `--use_fast_math`), Rust↔CUDA FFI `#[repr(C)]` 정렬·패딩·포인터 불변식, **Windows WDDM 환경 특화 최적화**(런치 배칭, 커널 분할로 TDR 2초 회피, WDDM vs TCC 커맨드 큐 플러시 특성 — 현재 `windows-timer-resolution-1ms` 1건뿐), `cuBLASLt` 휴리스틱 사전 탐색·캐싱 및 단일 아레나 내부 워크스페이스 주입 패턴, `cudaHostRegister`/pinned 메모리와 Rust 수명·Drop 안전 관리.
3. **관절 강체·접촉 물리 GPU 커널의 구체적 구현 패턴**
   - `mujoco_warp`·`brax`·`Genesis`·`newton`·`avian` 등이 들어 있으나, 실제 물리 엔진을 CUDA로 새로 짤 때 필요한 단계별 구현 기법이 얇다(반면 `slot:integrator`는 항공 CFD/열역학/FEM/AD 기법으로 채워져 있음).
   - **누락 핵심 기법**: Featherstone 알고리즘(ABA · CRBA · RNEA)의 `thread-per-env` vs `warp-per-env` vs 레벨별 트리 병렬화 선택 기준과 레지스터 압박 해소, GPU 광역 충돌(Sweep-and-Prune · LBVH · 공간 해시), 분기 없는 협역 충돌(GJK/EPA · SAT · 해석적 primitive-pair · SDF 조회), 접촉 제약 솔버(PGS · TGS · XPBD · ADMM · Primal-Dual Newton)의 워프 협동 구현·접촉 임펄스 웜스타트·아일랜드 슬리핑.
4. **다양한 RL 관측·행동 공간 및 정책 네트워크 구조**
   - 현재 `fta-core`와 온톨로지 v1 배치는 소형 MLP + 저차원 상태(카트폴)에 치우쳐 있다.
   - **누락 핵심 기법**: 픽셀/이미지 관측(Atari/비전 RL)의 `uint8 → bf16/fp16` 융합 정규화·제로카피 프레임 스태킹·NHWC Tensor Core 합성곱, 순환 정책(RNN/GRU/LSTM)의 CUDA Graph 내 `done` 마스크 은닉상태 초기화 및 청크 BPTT, 이산/MultiDiscrete/연속 행동 분포의 호스트 동기화 없는 장치 내 샘플링(Gumbel-Max · 역CDF · 수치 안정 엔트로피), 관측·보상 정규화용 병렬 Welford RunningMeanStd(블록 병합).
5. **RL 핵심 `slot:loss`(0건) · `slot:scan`(1건) 특화 커널 기법**
   - PPO/SAC 손실과 기울기 계산을 한 커널로 융합하는 기법(예: 로그확률·클립 비율·엔트로피·가치 클리핑·어드밴티지 정규화·역전파 1패스 융합), 에피소드 `done` 경계 리셋을 포함한 병렬 Blelloch/Warp-scan GAE 및 n-step 리턴 계산 기법이 슬롯 메뉴에 전혀 배치되어 있지 않다.

---

### [P2-3] 현재 방식대로 갱신(새 저장소·기법 추가)할 때 생길 문제

1. **저장소 1개·기법 3개 추가에 필요한 8단계 수동·재컴파일 연쇄 작업**
   - 현재 파이프라인은 ① `ontology/repos/*.yaml` + `analyses/*.md` 작성 → ② `ontology/TECHNIQUES.md` 수동 추가 → ③ `tfa build` → ④ `harness/src/cardbuild.rs`의 Rust 상수(`CAT`/`KW`/`OVERRIDE`/`NONE`/`WEAKEN`) 수정 및 **`cargo build --release` 재컴파일** → ⑤ `tfa card build` → ⑥ 7개 `placement/*.yaml` 중 평균 2~3개 파일 수동 편집 → ⑦ `part:*` 배치 시 `native/fta-core/parts/*.yaml` `embeds` 수정 + 실제 부품 구현 → ⑧ `tfa onto index` (GPU 락 + 임베딩 재계산) 순서를 밟아야 한다.
   - 규칙이 Rust 코드(`cardbuild.rs`)에 하드코딩되어 있고, 배치 표가 7개 파일에 중복 저장되어 있어 갱신 비용이 기법 수×카드 수로 불어난다.
2. **병렬 수집 시 중복·싱글톤 선형 폭발**
   - `TECHNIQUES.md`가 이미 1,909줄이라 분석 에이전트 프롬프트에 전부 넣기 어렵다. 기법 추가 전 임베딩 유사도 기반 중복 확인 게이트가 없으므로 저장소를 609→1,000개로 늘리면 지금의 80.5% 싱글톤 비율과 미병합 중복이 그대로 누적된다.
3. **슬롯 메뉴 컨텍스트 붕괴 가속**
   - 현재도 `slot:integrator`가 160줄인데, 새 시뮬/솔버 저장소를 추가할수록 `slot:integrator`·`slot:solve`·`slot:observe` 메뉴가 200~300줄 이상으로 비대해져 워커가 정작 중요한 5~10개 기법을 놓친다.
4. **다중 카드 배치의 취약한 연동(`cardbuild.rs` 변경 시 연쇄 깨짐)**
   - `cardbuild.rs`의 `KW` 정규식이나 기법 `name`이 조금만 바뀌어도 특정 기법이 어떤 카드에서 빠지거나 새로 들어가고, 곧바로 `placement/*.yaml`의 `extra`/`unplaced` 오류를 연쇄 유발한다. 기법 하나를 `part:X`에서 `slot:Y`로 옮길 때도 최대 5개 `placement/*.yaml`을 일일이 찾아 수정해야 한다.
5. **단일 시점 스냅샷 노후화(커밋 리프레시 부재)**
   - 609개 저장소 전부가 `analyzed: 2026-12-12` 단일 날짜다. `mujoco_warp`, `PufferLib`, `cutlass`, `vllm`처럼 빠르게 변하는 핵심 저장소를 최신 커밋으로 갱신할 때 기존 `evidence[].path`/`symbol` 유효성을 확인하거나 증분 갱신하는 절차가 없다.

---

## 3. 고칠 방향 (우선순위별 실행 로드맵)

### 1단계 — 즉시 복구 (P0 해소)

1. **대표 제목·분류 결정 로직 수정 (`harness/src/aggregate.rs`)**
   - `ontology/TECHNIQUES.md`(향후 `ontology/catalog.yaml`)의 정본 `name`·`category`를 최우선(SSOT)으로 사용한다. `repos/*.yaml`의 `name` 필드는 해당 저장소의 구현 요약(`impl_note` 등)으로 역할을 분리하고, `aggregate.rs`의 `BTreeMap::max_by_key` 동률 채택을 제거한다.
   - `category` 불일치(121건)는 `tfa validate`에서 경고/오류로 잡아 정본 분류 하나로 통일한다.
2. **배치 표와 `fta-core`/`codegen`의 정직한 정합성 회복**
   - `native/fta-core/parts/*.yaml`에 실제 구현·테스트된 기법만 `part:*`로 유지한다.
   - 미구현 194건(및 `api: "(not built)"`인 `part:smem_pages`)은 ① 실제로 워커가 짜야 하면 `slot:*`로 이동, ② 추후 부품화 예정이면 `vocab.yaml`에 `planned_part:<name>`(또는 별도 백로그)을 두거나 `slot:*`에 임시 배치해 **워커가 "이미 부품에 있다"고 착각하는 사각지대를 즉시 제거**한다.
   - `generator:arena_once`의 `liveness-buffer-reuse`, `generator:soa_buffers`의 비-SoA 항목(`jax-ring-replay-buffer` 등)도 실제 `codegen.rs`가 생성하는 기능과 1:1 대조해 정리한다.
   - 이후 `tfa card coverage --placement`가 진짜 PASS가 되도록 CI에 편입한다.
3. **슬롯 메뉴 누수 차단 및 상한제 도입 (`harness/src/native_new.rs`, `card_coverage.rs`)**
   - 각 `slot:<kind>`의 소유 모듈(`integrator/contact/solve → sim`, `observe/reset → obs`, `mlp → policy`, `optimizer/loss/scan → algo`, `io → datapath`)을 `vocab.yaml`에 명시하고, **소유 카드가 `none`으로 기각한 기법은 타 카드에서 해당 슬롯으로 들어오지 못하게 차단**한다(단번에 70쌍 누수 제거).
   - `part:*`와 `slot:*` 동시 배치 모순(31건)을 `card_coverage.rs`의 `conflicts` 오류로 승격한다.
   - 생성 `.cu` 파일 헤더 메뉴는 **슬롯당 핵심 12~20개(Tier 1: 일반 적용 + 고신뢰)**로 제한하고, 각 항목에 실행 지시 `note`를 필수화한다(빈 `note` 금지). 특수 상황(예: 적응 스텝, 희소 격자, 테이블 보간) 기법은 `Tier 2`로 내려 헤더에서 빼고 `tfa onto search`로 찾게 한다.
   - 빈 `slot:loss`(0개)와 `slot:scan`(1개)에 PPO/SAC 융합 손실 및 병렬 스캔 기법을 우선 채운다.
4. **URL·가짜 커밋·고아 링크 복구 (`harness/src/model.rs`, `onto_search.rs`, `validate.rs`)**
   - `blob_url()`과 `onto_search.rs:154`에서 `path`가 `http://`·`https://`로 시작하면 그대로 반환하도록 고쳐 깨진 이중 URL 120건을 즉시 복구한다.
   - `ref__*.yaml` 17개는 스키마에 `source_kind: repo | paper | doc`을 도입해, `paper`/`doc`은 가짜 `commit: 0000...` 대신 `url` + `accessed: YYYY-MM-DD`(또는 arXiv 버전 `v2`)를 필수화한다. `validate.rs`는 `source_kind: repo`일 때 전부 `0`인 SHA를 거부한다.
   - 누락된 `analyses/ref__*.md` 8건을 생성하거나 `ref__*.yaml`의 `analyses` 링크를 실제 분할된 `analyses/ref__*-*.md`로 매핑하고, 고아 항목 `kernel-attribute-dump`를 정리(근거 추가 또는 `TECHNIQUES.md` 제거)한다.

### 2단계 — 구조 개편 (P1 해소)

1. **온톨로지 2계층 분리 + 단일 정본 배치(1 technique → 1 placement)**
   - **Layer A (연구 아카이브)**: `ontology/repos/*.yaml`, `ontology/techniques/*.md` — 폭넓은 저장소·논문 근거를 보존.
   - **Layer B (v1 실행 카탈로그)**: 기법 정본(`ontology/catalog.yaml`, 기존 `TECHNIQUES.md`를 기계 판독 가능 YAML로 승격)에 아래 3개 축을 필수 부여:
     - `semantics`: `bit-exact` | `tol-preserving` | `approx-numerics` | `algorithm-changing`
     - `runtime_scope`: `cuda-native` | `rust-host` | `multi-gpu` | `cpu-simd` | `framework-jit` | `llm-v2` | `offline-outer-loop`
     - `tier`: `core` (슬롯 메뉴 직삽입) | `situational` (검색 조회) | `reference` (참고용·비활성)
   - 이 3개 축으로 필터링하면 v1 실행 대상(~600~800개)이 자동 추출되며, **7개 카드에 같은 기법을 중복 배치하는 4,050행 구조를 폐지하고 `기법 1개 → 1개의 정본 배치(primary_place + applicable_modules)`로 통합**한다. 이렇게 하면 교차 카드 모순(`part:*` vs `slot:*`, `none` 누수)이 구조적으로 원천 봉쇄된다.
2. **`cardbuild.rs` 하드코딩 제거 및 SSOT 통합**
   - `cardbuild.rs`의 `CAT`/`KW`/`OVERRIDE`/`NONE`/`WEAKEN`을 `ontology/cards/rules.yaml`로 외부화해 Rust 재컴파일 없이 규칙을 조정하게 한다.
   - `ontology/vocab.yaml`을 유일한 어휘 원천으로 두고, `SCHEMA.md`의 어휘 목록과 `TECHNIQUES.md`는 `tfa build`가 자동 생성해 드리프트를 영구 제거한다.
   - `PILLARS.yaml`에 누락된 `jit-compilation`과 5개 병목을 반영하고, `harness/src/mcp.rs:280`의 서버 `instructions`를 네이티브 재작성 흐름 + `tfa_onto_search` 기준으로 갱신한다.
3. **중복 통폐합 및 정량 근거 강화**
   - `embeddings.bin` 코사인 ≥ 0.88 후보 51쌍(및 0.85~0.88 상위 클러스터)을 우선 리뷰해 병합하고, `ALIASES.md`를 `ontology/aliases.yaml`로 승격해 `tfa validate`·`tfa onto search`가 옛 ID를 자동 치환하도록 한다.
   - `relevance: none` 저장소의 일반론 기법(`tight-feedback-loop-first` 등)은 `tier: reference`로 분리한다.
4. **`tfa onto search` 검색 품질·속도 개선 (`harness/src/onto_search.rs`)**
   - `none`/`v2` 배치 청크(2,408건)는 색인 또는 기본 검색 대상에서 제외(`--include-inactive` 플래그로만 허용).
   - `search()` 결과를 **`tech` 단위로 그룹핑**(기법 1개 = 결과 1행 + 최고 점수 evidence 1~2개 첨부)해 `eval()`과 실제 UX를 일치시킨다.
   - 임베딩 모델 미설치 환경에서도 자연어 검색이 동작하도록 경량 BM25/트라이그램 폴백을 복원하고, `aliases.yaml`을 쿼리 확장에 연결한다.
   - MCP 서버 모드에서는 `Searcher`(청크 + `embeddings.bin` + 토크나이저/가중치)를 프로세스 메모리에 1회 로드·캐싱해 질의 지연을 ~3초에서 <100ms로 줄인다.

### 3단계 — 도메인 공백 보강 (P2)

- **Off-policy RL / Replay**: `leanrl`, `sbx` (Stable-Baselines3 JAX), `torchrl` (GPU ReplayBuffer/PER), `fast-td3`, `tdmpc2` 등 고속 off-policy 구현에서 GPU 링 버퍼·PER·고 UTD·앙상블 크리틱·Polyak 융합·SAC 수치 안정 로그확률을 추출.
- **Rust+CUDA 네이티브 & Windows**: `cudarc`, `cubecl`, `burn`, `dfdx` 및 NVIDIA CUDA/cuBLASLt 공식 샘플에서 `build.rs`/`nvcc` 커널별 플래그·`#[repr(C)]` FFI·cuBLASLt 워크스페이스 아레나·WDDM 런치 배칭/TDR 분할 기법을 추출.
- **관절 강체·접촉 GPU 물리**: `mujoco_warp`, `newton-physics/newton`, `Genesis`, `google/brax`, `NVIDIA/warp`의 충돌(BVH/SAP/GJK/EPA/SDF)·관절 동역학(ABA/CRBA/RNEA)·접촉 솔버(PGS/TGS/XPBD/ADMM/Newton) 구현을 심층 재추출해 `slot:contact`·`slot:solve`·`slot:integrator` 핵심 메뉴로 정리.
- **RL 관측/RNN/분포/손실·스캔**: `PufferLib`, `SampleFactory`, `EnvPool`, `IsaacLab`에서 CNN 프레임 스태킹·RNN `done` 리셋·Gumbel-Max/역CDF 샘플링·Welford RunningMeanStd·융합 PPO/SAC 손실(`slot:loss`)·병렬 Blelloch/Warp-scan GAE(`slot:scan`)를 보강.

---

## 4. 지속 가능한 온톨로지 갱신 절차 제안

현재의 "병렬 에이전트가 대량 YAML을 찍어 내고 사후 수작업으로 4,050건 배치하는" 방식은 609개 시점에서 이미 유지보수 한계에 도달했다. 앞으로 새 저장소·기법을 추가할 때는 다음 **6단계 게이트 절차**를 제안한다.

### 단계별 절차

1. **사전 스코프 필터 (수집 전)**
   - 새 저장소를 추가하기 전 `target_tier`(v1 RL+Sim Rust/CUDA 핵심 vs v2 LLM vs 참고)를 먼저 판정한다.
   - `relevance: none` 저장소는 **기법을 온톨로지에 넣지 않고** `work/rejected_repos.md`에 1줄 사유만 남긴다(측정·검증 도구의 특출난 기법만 예외적으로 `layer: base`로 승격).
2. **임베딩 기반 중복 사전 조회 (기법 ID 생성 전)**
   - 새 기법을 `new: true`로 만들기 전에 반드시 `tfa onto search --kind technique "<기법 설명>"`을 실행해 상위 5개(코사인 ≥ 0.82)를 확인한다.
   - 기존 기법과 메커니즘이 같으면 기존 ID를 재사용하고, 구현 맥락만 다르면 `repos/*.yaml`의 `impl_note`(구현 메모)·`excerpt`·`pitfalls`에 사례로만 추가한다.
   - `evidence`는 `source_kind: repo`일 때 **실제 소스코드 파일(.cu/.cuh/.rs/.cpp/.py 등) + 정확한 함수/심볼명 + 40-hex 실존 커밋**을 필수 요건으로 한다(README/docs만 있는 경우 `evidence_kind: doc`으로 명시 구분).
3. **강화된 자동 검증 게이트 (`tfa validate --strict`)**
   - 아래 검사를 `tfa validate`에 추가해 오류 0일 때만 병합 허용:
     - `source_kind: repo`에서 `0000...` 가짜 커밋 거부, `evidence[].path`에 `http(s)://`·공백·`#L`·상대경로 탈출(`..`) 거부.
     - `aliases.yaml`에 있는 옛 ID 사용 시 자동 오류 + 정식 ID 안내.
     - `repos/*.yaml` ↔ `analyses/*.md` 1:1 매칭(문서 전용 `ref__*`는 별도 규칙).
     - `new: true` 기법이 기존 `embeddings.bin` 기법과 코사인 ≥ 0.88이면 **중복 의심 경고/차단**(`--allow-similar <reason>` 명시 시만 통과).
     - `TECHNIQUES.md`(또는 `catalog.yaml`)의 정본 `category`와 다른 `category` 기록 시 오류.
4. **정본 카탈로그 승격 (`tfa onto promote`)**
   - `new: true` 기법을 `ontology/catalog.yaml`로 승격하는 전용 명령을 둔다. 승격 시 필수 입력:
     - 간결한 정본 제목(≤ 25자), 정본 `category`, `semantics`(`tol-preserving` 등), `runtime_scope`, `tier`(`core`/`situational`/`reference`).
     - **단일 정본 배치(`primary_place`)**와 실행 지시 `note` 1줄.
   - 승격 완료 시 해당 `repos/*.yaml`의 `new: true`를 `false`로 자동 갱신한다.
5. **구현 계약 교차 검증 (`tfa card coverage --placement`)**
   - `primary_place`가 `part:<p>`이면 `native/fta-core/parts/<p>.yaml`의 `embeds`에 실제 구현·테스트가 들어 있는지 즉시 검증한다(미구현이면 `planned_part:<p>` 또는 `slot:<k>`로 강제).
   - `slot:<k>`의 `tier: core` 항목이 상한(예: 20개)을 넘으면 기존 항목을 `situational`로 내리거나 중복 병합하도록 게이트에서 경고한다.
6. **원자적 아티팩트 재빌드 & 검색 회귀 검사**
   - 단일 명령 `tfa onto refresh`(가칭)가 순서대로 실행:
     `tfa validate --strict` → `tfa build` (`techniques/*.md`, `index.json`, `SCHEMA.md` 어휘 섹션, `docs/*` 자동 갱신) → `tfa card build` → `tfa card coverage --placement` → `tfa onto index` (증분 해시 임베딩) → `tfa onto eval evals/onto_search/queries.yaml` (검색 R@5/MRR@10 회귀 방지).
   - **주기적 유지보수**: 핵심 RL/시뮬/커널 저장소 상위 20~30개(`mujoco_warp`, `PufferLib`, `cutlass`, `IsaacLab`, `Genesis`, `newton` 등)는 분기마다 HEAD 커밋 diff를 점검해 깨진 심볼·신규 기법을 증분 반영하고, 분기 1회 `embeddings.bin` 상위 유사 쌍(≥ 0.87)을 정리한다.

---

## 5. 부록: 직접 열어 확인한 주요 표본 파일

| 파일 경로 | 직접 확인한 사실 |
|---|---|
| `ontology/SCHEMA.md` vs `ontology/vocab.yaml` | `SCHEMA.md`에 분류 26개·도메인 16개·병목 16개·`int8` 누락 |
| `ontology/PILLARS.yaml` | `jit-compilation` 분류 및 5개 병목 누락 |
| `ontology/TECHNIQUES.md` | 깔끔한 정본 제목이 존재하나 `aggregate.rs`가 무시함; `kernel-attribute-dump` 고아 |
| `ontology/ALIASES.md` | 175건 병합 기록; `repos/*.yaml`에 잔여 옛 ID는 0건이나 자동 검증 미연동 |
| `ontology/techniques/cuda-graph-capture.md` | 27개 저장소 대표 제목이 `"학습 스텝의 순전파+역전파만..."`으로 오염, `다른 이름` 27문장 나열 |
| `ontology/techniques/activation-compression.md` | 깨진 이중 URL(`.../blob/0000.../https://openai.com/...`) + 없는 `analyses/ref__openai.md` 링크 |
| `ontology/techniques/kpls-reduced-kriging.md`, `pls-projected-kriging.md` | 완전 동일한 KPLS 기법이 두 개 ID로 분열(코사인 0.9254) |
| `ontology/techniques/tight-feedback-loop-first.md` | `mattpocock/skills`의 일반 디버깅 스킬 문서(`SKILL.md`)가 v1 활성 기법으로 등재 |
| `ontology/repos/ref__alibaba.yaml`, `ref__deepseek.yaml` | 가짜 `commit: 0000...` (무따옴표/따옴표 혼재), `evidence.path`에 arXiv URL 직접 삽입 |
| `ontology/repos/alibaba__Pai-Megatron-Patch.yaml` | 4개 기법 중 3개가 `README.md` 셸 변수 주석만 근거로 제시 |
| `ontology/repos/anomalyco__rune.yaml` | `relevance: none` UI 프레임워크이나 3개 기법이 v1 활성 배치 |
| `ontology/repos/PufferAI__PufferLib.yaml`, `google-deepmind__mujoco_warp.yaml`, `vwxyzjn__cleanrl.yaml` | 양질의 코드 발췌·심볼·함정 사례(온톨로지의 바람직한 기준 표본) |
| `ontology/cards/placement/sim.yaml`, `vocab.yaml` | `shared-memory-stencil-cache` → `generator:soa_buffers` 오배치; `sim.yaml`이 `none` 기각한 기법이 타 카드에서 `slot:integrator`로 누수 |
| `native/fta-core/parts/smem_pages.yaml`, `fused_mlp.yaml` | `smem_pages`는 `api: "(not built)"`, `embeds: []`인데 7개 기법 배치됨; `fused_mlp`는 11건만 등록 vs 49건 배치 |
| `work/h1/cartpole_ppo/.tfa/wt/algo/sim/kernels/sim_step.cu`, `ppo_loss.cu` | 실생성 `.cu` 파일에 `integrator` 메뉴 160개(161줄 잡음) 주입 vs `loss` 메뉴 0개 |
| `harness/src/aggregate.rs`, `validate.rs`, `cardbuild.rs`, `card_coverage.rs`, `native_new.rs`, `codegen.rs`, `onto_search.rs`, `model.rs`, `mcp.rs` | 동률 버그, `blob_url` 이중 URL 버그, `layout()` 비-앨리어싱, `search()` 중복 미제거, `mcp.rs` 구버전 instructions 확인 |
| `work/AGENT_BRIEF.md`, `work/EXPAND_BRIEF.md` | 병렬 수집·URL `evidence.path` 지시 등 구조적 원인의 발원지 확인 |
