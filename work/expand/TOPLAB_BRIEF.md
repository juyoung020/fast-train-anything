# 최상위 연구소 조사 지시 (area_16~19)

목표: 대형 연구소가 공개한 학습·추론·시뮬 최적화 기법을 코드와 공개 문서(기술 보고서·논문·공식 블로그) 양쪽에서 모은다.

절차:
1. work/EXPAND_BRIEF.md, work/AGENT_BRIEF.md(끝의 "추가 관점" 포함), ontology/SCHEMA.md, vocab.yaml, PILLARS.yaml, TECHNIQUES.md 를 먼저 읽는다.
2. 맡은 연구소의 공개 저장소를 전부 훑어 학습 속도에 관계된 것을 고른다. ontology/repos/ 에 이미 있으면 건너뛴다(다른 에이전트가 쓰는 중일 수 있으니 쓰기 직전에 다시 확인).
   고른 목록은 work/expand/area_XX.txt 에 owner/repo 한 줄씩.
3. 저장소: 평소대로 yaml + analyses md. 핫루프 코드 발췌(레지스터·메모리 계층·통신 수준)를 우선.
4. 공개 문서: 기술 보고서·논문(arxiv)·공식 블로그를 analyses/ref__<연구소>-<제목>.md 로 요약.
   - 학습 인프라 절(정밀도, 병렬화, 통신 겹치기, 메모리, 스케줄, 장애 복구, 데이터 파이프라인)을 중심으로 수치 그대로 인용.
   - 기법은 해당 저장소 yaml 의 techniques 에 evidence path 로 URL(arxiv abs/pdf 주소, 블로그 주소)을 넣어 연결. 코드가 없는 문서 전용 기법은 ontology/repos/ref__<연구소>.yaml 하나에 모은다(repo: "ref/<연구소>", commit 은 0 40개).
5. 읽기만: clone·설치·실행·GPU 금지. 파일은 raw.githubusercontent.com, 문서는 웹 페치. 검사기 E 0 까지.
6. 보고(한국어): 고른 수, 새 기법 id, 연구소의 "비밀 무기" 10개(수치 포함).
