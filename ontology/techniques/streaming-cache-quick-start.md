# 토큰화 결과를 TensorStore(Zarr) 열 저장 캐시(data+offsets JaggedArray)로 쓰면서 동시에 읽어 캐시 구축 중에도 학습 시작 (`streaming-cache-quick-start`)

- 분류: `preprocessing-reduction`
- 병목: `dataloader-stall`, `gpu-idle`, `preprocessing-cost`
- 사용 저장소: 1개

다른 이름: 토큰화 결과를 TensorStore(Zarr) 열 저장 캐시(data+offsets JaggedArray)로 쓰면서 동시에 읽어 캐시 구축 중에도 학습 시작, 원장(ledger)으로 재사용 오류 방지

## 사례

### [marin-community/levanter](../../analyses/marin-community__levanter.md)

- 근거: [docs/design/Data-Loader-Design.md · Cache Design / Quick Start](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/docs/design/Data-Loader-Design.md), [src/levanter/store/jagged_array.py · JaggedArrayStore](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/store/jagged_array.py), [src/levanter/store/cache.py · build_or_load_cache](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/store/cache.py)
- 학습에 쓰는 법: 전처리를 별도 단계로 기다리지 말고 백그라운드 생산 + 앞부분부터 학습 소비.
- 함정: 셔플은 전체 길이를 알아야 해서 quick start와 양립 불가(문서: logically impossible).

