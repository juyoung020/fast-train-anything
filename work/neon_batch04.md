# Neon High 작업: batch_04 나머지 10개 저장소 분석

프로젝트 루트: C:\Users\user one\Desktop\training-fast-anything

먼저 아래 파일을 읽고 그대로 따른다.
- work/AGENT_BRIEF.md ("검사기", "GitHub API 한도" 절 포함)
- ontology/SCHEMA.md, ontology/vocab.yaml, ontology/TECHNIQUES.md
- 예시 기록 하나: ontology/repos/byuflowlab__SixDOF.jl.yaml 와 analyses/byuflowlab__SixDOF.jl.md

대상 (한 저장소씩 끝까지):
1. emircansurucu/missile-guidance-sim
2. e271828e/Redstone.jl
3. flight-test-engineering/PSim-RCAM
4. shahilrozmi/c172s-flight-dynamics-autopilot-lab
5. onurtuncer/Aetherion
6. jxjo/AirfoilEditor
7. SciML/NonlinearSolve.jl
8. NationalSecurityAgency/ghidra
9. byuflowlab/flightlab
10. nasa/cea

저장소마다 두 파일을 쓴다: ontology/repos/<owner>__<repo>.yaml, analyses/<owner>__<repo>.md
- 관점: 시뮬·학습·수치계산을 빠르게 만드는 기법(핫루프, 메모리 배치, 풀이기, 병렬화, 캐시, 검증). 무기·보안 기능 자체의 상세는 쓰지 말고 계산 성능 기법만.
- 학습·시뮬 고속화와 무관하면 relevance: none 으로 짧게.
- commit 은 40자리 sha (gh api repos/O/R/commits/HEAD --jq .sha).
- 파일 내용은 curl -sL https://raw.githubusercontent.com/O/R/<sha>/<path> 로 읽는다. clone·설치·실행·GPU 사용 금지. code search 금지.
- 기록마다 검사: harness/target/release/tfa.exe validate --root . --strict 출력에서 그 파일 이름 줄의 E 가 0 이 될 때까지 고친다.
- 다른 파일은 건드리지 않는다.

끝나면 한국어로 짧게 보고: 저장소별 relevance, 새 기법 id 목록, 가장 값진 발견 3개.
