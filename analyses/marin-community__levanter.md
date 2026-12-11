# marin-community/levanter — JAX 결정적 LLM 학습기

## 개요
JAX+Haliax(이름 축) 학습기. 데이터 파이프라인 설계 문서(`docs/design/Data-Loader-Design.md`)가 특히 값지다 — 결정성·즉시 재개·quick start·랜덤 접근을 동시에 만족.

## 기법
1. **스트리밍 캐시 + quick start**: 토큰화 결과를 TensorStore 열 저장(JaggedArray: data+offsets)으로 쓰면서 동시에 읽음 → 캐시가 다 만들어지기 전에 학습 시작.
2. **비동기 로더** (`data/loader.py`): asyncio 생산자, prefetch 32, 버퍼 64, `make_array_from_callback` 으로 장치 샤드 직접, 느린 단계 watchdog 경고.
3. **의사난수 순열 셔플** (`data/_prp.py`): 셔플 버퍼 없이 결정적, 재개 O(1).
4. **scan 마이크로배치 누적** (`grad_accum.py`): (AccumStep, Microbatch) reshape + scan.
5. **시간+스텝 체크포인트 정책** (`checkpoint.py`).
6. 옵티마이저 모음(Muon, SOAP, Kron, Sophia...).

## 측정
프로파일러 플래그로 5~105 스텝 구간 트레이스, Perfetto 업로드.

## 학습에 쓰는 법
RL 리플레이·오프라인 데이터 전처리도 "백그라운드 캐시 생산 + 앞부분부터 소비 + 순열 셔플"로.

## 출처
- https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/docs/design/Data-Loader-Design.md
- https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/docs/Performance-Guide.md
- https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/data/loader.py
- https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/grad_accum.py
- https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/checkpoint.py
- https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/store/jagged_array.py
