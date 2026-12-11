# alopezrivera/huracan (relevance: none)

- 0차원 공기흡입 엔진 사이클 해석용 교육 패키지(GPL-3.0, 커밋 `eed2a8b6`). 구성품마다 닫힌 꼴 등엔트로피 관계를 쓰고(`huracan/thermo/processes.py`), 시스템은 스트림 순서대로 한 번만 실행한다(`huracan/engine.py` `system.run`). 반복 풀이·병렬화·캐시는 없다.
- 검증: `tests/verification/*` 에서 구성품별 전온도·전압력을 기준값과 비교한다(오차 0.1% 이내).
- 학습 고속화와는 관련이 없다. 비행 환경에 넣을 값싼 추력 근사 모델로는 쓸 만하다(추정).
- 출처: https://github.com/alopezrivera/huracan/blob/eed2a8b6bd17b0325bad65ef3e89907d989ae172/huracan/engine.py
