# 분석 에이전트 지시서 (training-fast-anything)

목표: "어떤 학습(RL·ML·시뮬 기반 학습)이든 빠르게 만드는" 스킬 training-fast-anything 의 재료를 모은다.
맡은 저장소마다 코드를 깊게 읽어 **성능 최적화 기법**과 **수학적 최적화 기법**을 빠짐없이 뽑아 온톨로지 기록으로 남긴다.

## 규칙
- 읽기는 `gh api`로만(Git Bash). clone·설치·실행·GPU 사용 금지. 예:
  - `gh api repos/O/R --jq '{d:.description,s:.stargazers_count,l:.license.spdx_id,b:.default_branch}'`
  - `gh api repos/O/R/commits/HEAD --jq .sha`
  - `gh api "repos/O/R/git/trees/HEAD?recursive=1" --jq '.tree[].path'` (큰 저장소는 grep으로 관련 경로만)
  - `gh api repos/O/R/contents/PATH --jq .content | base64 -d`
  - 코드 검색: `gh api -X GET search/code -f q='repo:O/R jit'` (rate limit 주의, 남용 금지)
- 깊이: README·docs·benchmarks 만이 아니라 **핫루프 소스 파일을 직접** 읽는다. 저장소당 대개 5~15 파일. 거대 저장소(jax, mujoco, bevy, drake, SU2 등)는 성능 관련 디렉터리를 골라 읽는다.
- 사실만: 수치는 저장소가 발표한 값·코드에서 읽은 값만. 추론은 "추정:"으로 표시. 모든 기법에 evidence(경로+심볼) 필수.
- 관련 없어 보이는 저장소(문서 도구, 린터, 노트앱 등)도 읽고 `relevance: none|partial`로 기록. 그 안에도 빌드 캐시·증분 처리·병렬 실행 같은 기법이 있으면 적는다.
- 기법 id 는 `ontology/TECHNIQUES.md`의 것을 재사용, 없으면 새 kebab-case id + `new: true`.
- `work/seed_repo_notes/<owner>__<repo>.md` 가 있으면 이미 조사한 메모이니 기반으로 쓰고 보강한다.

## 출력 (저장소마다 2개 파일, 파일명 `<owner>__<repo>`; repo 이름의 `/`는 `__`)
1. `ontology/repos/<owner>__<repo>.yaml` — `ontology/SCHEMA.md` 스키마 그대로, 한국어 서술. YAML 문법 오류 없게(문자열에 `:` 있으면 따옴표).
2. `analyses/<owner>__<repo>.md` — 사람이 읽는 분석: 개요 / 속도 주장 표 / 기법(병목·구현 위치·코드 발췌·효과·함정·학습에 쓰는 법) / 검증·측정 방법 / 반면교사 / 출처 링크(https://github.com/O/R/blob/<sha>/path). relevance none이면 5줄 이내.

## 끝나면
짧게 보고: 처리한 저장소 수, relevance별 개수, 새로 만든 기법 id 목록(한 줄 설명), 가장 값진 발견 5개.

## 검사기 (필수)
저장소 기록을 쓸 때마다 검사기를 돌려 E(오류)가 0이 될 때까지 고친다:
`"/c/Users/user one/Desktop/training-fast-anything/harness/target/release/tfa.exe" validate --root "/c/Users/user one/Desktop/training-fast-anything" --strict 2>&1 | grep -A20 "<owner>__<repo>"`
- 어휘는 `ontology/vocab.yaml` 이 정답(domain 에 category 이름 쓰지 말 것 등).
- 다른 에이전트 파일의 오류는 무시하고 자기 파일만 고친다.

## GitHub API 한도 (필수, 12-12 추가)
에이전트 30개 가까이가 한 토큰(시간당 5,000회)을 나눠 쓴다.
- 파일 내용은 **`curl -sL https://raw.githubusercontent.com/O/R/<sha>/<path>`** 로 읽는다(API 한도 안 씀). `gh api .../contents` 는 쓰지 않는다.
- `gh api` 는 저장소당 메타 1회 + sha 1회 + tree 1회 정도만.
- code search API 는 쓰지 않는다(분당 10회).
- `gh api rate_limit --jq .resources.core.remaining` 가 300 아래면 raw 읽기만 하고, tree 대신 README·docs 링크를 따라간다.
- 어휘가 늘었다(`ontology/vocab.yaml` 다시 읽을 것): LLM·분산·커널·SIMD·양자화 등 분야·분류·병목 추가.

## 추가 관점 (12-12, 필수)
큰 갈래 = 시뮬(포팅·스텝 고속화·학습 연결) · 학습 · GPU 꽉 채워 쓰기/스레드·동기화 줄이기 · 전처리/후처리 줄이기 · 바닥(측정·검증). 정리는 ontology/PILLARS.yaml.
새 분류: sim-porting, integrator-solver, contact-collision, gpu-residency, thread-sync-reduction, preprocessing-reduction, postprocessing-reduction.
새 병목: preprocessing-cost, postprocessing-cost, thread-oversubscription, lock-contention, gpu-idle.
특히 놓치지 말 것: 스레드 수·락·동기화를 줄이는 코드, GPU 가 노는 구간을 없애는 코드, 데이터 전처리(디코딩·정규화·토큰화·증강)와 후처리(평가·로그·체크포인트·결과 변환)를 줄이거나 GPU/비동기로 옮기는 코드.
