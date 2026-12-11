# NVIDIA/skills

## 개요
NVIDIA 제품별 에이전트 스킬 모음이다(SKILL.md 724개). 코드는 없고 절차와 체크리스트로 되어 있다. 이 프로젝트의 스킬 재료로 바로 쓸 수 있다.

## 속도 주장
없다.

## 기법
- **sim-step-graph-review-checklist** (`skills/newton-performance/SKILL.md` 5절). 시뮬 스텝 루프를 검토할 때 보는 6가지다.
  1. 충돌까지 포함한 프레임 전체를 그래프 하나로 캡처했는지, 캡처 전에 워밍업했는지
  2. 서브스텝 수가 홀수인데 캡처된 프레임 안에서 상태를 단순 스왑하고 있는지
  3. 캡처 후 배열을 제자리 쓰기 대신 새 배열로 바꿔 치우는지
  4. 프레임 안에서 호스트로 읽는 곳이 있는지(`.numpy()`, 접촉 수, print)
  5. 용량을 측정한 최댓값이 아니라 기본값으로 잡았는지, 오버플로를 검사하는지
  6. 서브스텝 루프 안에서 렌더나 로그를 하는지
- **scoped-timing-profile-first** (같은 파일 4절)
  - 시간 범위를 나눠서 잰다.
  - 워밍업, 컴파일, 첫 그래프 실행은 측정에서 뺀다.
  - 프로파일로 근거를 확인한 뒤에만 무엇을 바꿀지 정한다.
  - 한 번에 하나만 바꾼다. 서로 얽힌 설정은 범위를 정한 작은 스윕으로 본다.
  - 바꾸기 전후를 반복 측정하고 정확도 검사를 다시 돌린다. 둘 다 통과할 때만 유지한다.
- **frozen-reference-copy-port-loop** (`nsight-port-cpu-to-gpu`)
  - 원본은 `{fn}_reference` 로 동결해 둔다.
  - 정확도 스크립트와 성능 스크립트를 따로 둔다.
  - 단계마다 3번 실패하면 멈춘다. 롤백 절차가 있다.
- **cuda-graph-scope-selection** (`nemo-mbridge-perf-cuda-graphs`)
  - 그래프 범위는 반복 전체 또는 TE 층별 중에서 고른다.
  - 제약: NaN 검사와 CPU 오프로딩과는 함께 쓸 수 없다. 정적 모양이 필요하다.

## 검증·측정
문서로 된 절차만 있다. 원문 결론: CPU 측정은 GPU 가속을 증명하지 못한다.

## 학습에 쓰는 법
GPU 시뮬과 학습 루프를 그래프로 묶을 때 리뷰 체크리스트로 쓴다. 특히 4번(호스트 읽기)과 6번(렌더·로그)이 GPU 유휴의 주범이다.

## 출처
- https://github.com/NVIDIA/skills/blob/77df7e6e2c3d0183984e589eec71739a415a0f66/skills/newton-performance/SKILL.md
- https://github.com/NVIDIA/skills/blob/77df7e6e2c3d0183984e589eec71739a415a0f66/skills/nsight-port-cpu-to-gpu/SKILL.md
- https://github.com/NVIDIA/skills/blob/77df7e6e2c3d0183984e589eec71739a415a0f66/skills/nemo-mbridge-perf-cuda-graphs/SKILL.md
