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
