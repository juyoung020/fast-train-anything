# fast-train-anything

**누가 "이 학습 빠르게 해줘" 한마디만 해도, 질문 없이 기존 코드를 Rust + CUDA 네이티브로 통째로 새로 짜서 프레임워크를 압도하는 속도를 내고, 결과가 원래와 같다는 것까지 자동으로 증명하는 Claude Code 플러그인.**

초등학생이 시켜도 Google DeepMind · DeepSeek · OpenAI · Meta · Anthropic 수준의 최적화가 나오는 것이 목표다.

> 상태: 개발 중(비공개). 속도 배수("N배 빠름")는 실측 사례가 나오기 전까지 주장하지 않는다.

## 핵심 원칙

1. **고치지 않고 새로 짠다.** 기존 코드(Python/PyTorch/JAX …)는 정답 기준(레퍼런스)으로만 쓴다. 물리 엔진(MuJoCo 등)까지 전부 C++/Rust/CUDA 로 새로 작성한다 — 프레임워크에는 피할 수 없는 병목(연산마다 커널 실행, 파이썬 디스패치, 숨은 호스트 동기화, 연산 사이 메모리 왕복)이 있기 때문이다.
2. **질문하지 않는다.** 설계 승인 단계 없이 바로 구현한다.
3. **측정은 처음 한 번, 끝에 한 번.** 기법을 하나씩 넣어 보며 재지 않는다. 적용 가능한 모든 최적화를 한꺼번에 적용한다.
4. **병렬로 한 번에 짠다.** 설계 단계에서 모듈 사이 약속(계약서: 버퍼·레이아웃·커널 순서·스트림·동기화 지점)을 전부 확정하고, 에이전트 여러 명이 동시에 각 모듈을 짠다.
5. **실패했을 때만 원인을 찾는다.** 정확도 검증은 적응형이고, 검증이 진행을 막지 않는다.

## 플러그인 구성

| 부품 | 역할 | 위치 | 상태 |
|---|---|---|---|
| 온톨로지 | 최상위 연구소·저장소 609곳에서 모은 기법 1,904개, 모든 기법에 커밋 고정 출처 | `ontology/`, `analyses/`, `docs/` | 완료 |
| 카드 | 기법을 모듈별로 빠짐없이 나눈 작업 목록(누락 시 검사 실패) | `ontology/cards/` | 진행 중 |
| 하네스 `tfa` | 측정·검증·판정 Rust 프로그램 + MCP 서버 | `harness/` — [사용서](docs/HARNESS.md) | v0.2, 네이티브 기능 추가 예정 |
| 네이티브 기반 부품 | 메모리 아레나, CUDA Graph, 융합 옵티마이저 등 검증된 바닥 코드(생성 프로젝트에 복사됨, 프레임워크 아님) | `native/` | 계획 |
| 스킬 | 에이전트 작업 절차서 | `skills/training-fast-anything/` | 새 흐름으로 재작성 예정 |
| 플러그인 포장 | Claude Code·Codex 설치 | `.claude-plugin/`, `.codex-plugin/`, `.mcp.json`, `commands/tfa.md`, `action.yml` | 뼈대 완료 |

## 사용자가 부르면 일어나는 일

1. **해부** — 레퍼런스가 *무엇을* 계산하는지 뽑아낸다(상태, 시뮬 수식, 네트워크, 손실·업데이트, 데이터 경로, 난수 지점).
2. **첫 측정 한 번** — 속도와 함께 정답 출력·난수를 같은 실행에서 기록한다.
3. **이론 상한 계산** — 이 GPU에서 최대 몇 배까지 가능한지(roofline / speed-of-light).
4. **설계 + 계약서** — 커널 순서, 버퍼, 스트림, 모듈별 적용 기법을 확정한다.
5. **에이전트 7명 동시 구현** — 시뮬 물리 / 관측·보상 / 신경망 / 알고리즘 / 루프 / 데이터 경로 / 검증. 각자 자기 카드의 기법을 전부 검토·적용한다.
6. **마지막 측정·검증 한 번** — 연산(L1) → 짧은 궤적(L2) → 물리량·분포(L3) 통과 시 완료. 학습 결과 비교(L4)는 백그라운드.
7. **실패하면** — 원인 최적화만 이분 탐색으로 찾아 끄고, "검증을 통과한 가장 빠른 판"을 남긴다.
8. **보고** — 몇 배 빨라졌는지, 이론 상한의 몇 %인지, 적용한 기법(근거 id), 빌드·실행 방법.

설계 기본값: 전부 GPU 상주, SoA 배치 환경, 스텝 전체를 CUDA Graph 하나로, 커널 융합, 루프 안 할당·호스트 동기화 0, bf16 계산 + fp32 누산.

## 에이전트가 대충 하는 것을 막는 장치

- **누락 없는 분류:** 기법 1,904개 전부를 모듈에 배정(여러 모듈 중복 허용). 빠지면 `tfa card coverage` 실패.
- **자기 보고를 믿지 않음:**
  - 기계 검사 — 동기화 횟수, 루프 내 할당, 스텝당 커널 수, CUDA Graph 사용 여부
  - 독립 검토 에이전트 — 작성자의 "적용함" 목록을 보지 않고 코드와 카드만으로 판정
  - 결과 숫자 — 이론 상한 대비 실제 %. 목표 미달 모듈은 다시 작업

## 범위

- **v1:** RL + 시뮬레이션. 카트폴 PPO로 검증 → 실제 카트 RL에 적용.
- **v2:** LLM 사전학습·파인튜닝·추론.
- 첫 대상 하드웨어: Windows 11, RTX 5070 Ti(sm_120), CUDA 13.4. Linux 빌드도 지원.

## 문서

- 설계: [docs/superpowers/specs/2026-12-12-native-rebuild-design.md](docs/superpowers/specs/2026-12-12-native-rebuild-design.md)
- 구현 계획: [docs/superpowers/plans/2026-12-12-native-rebuild.md](docs/superpowers/plans/2026-12-12-native-rebuild.md)
- 기법: [docs/CATALOG.md](docs/CATALOG.md), [docs/PILLARS.md](docs/PILLARS.md), [docs/BOTTLENECKS.md](docs/BOTTLENECKS.md), [docs/SPEED_CLAIMS.md](docs/SPEED_CLAIMS.md), [docs/ANTI_PATTERNS.md](docs/ANTI_PATTERNS.md)
- rust-anything · fast-anything 대비: [docs/SUPERSET_GAP.md](docs/SUPERSET_GAP.md)

## 빠른 시작 (현재 하네스)

```
cd harness && cargo build --release
tfa doctor
tfa setup
```
