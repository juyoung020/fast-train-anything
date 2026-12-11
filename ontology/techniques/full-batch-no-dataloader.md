# 미니배치 없을 때 데이터 전체를 한 배치로 미리 만들어 매 에폭 재사용(분산 시 랭크별 분할) (`full-batch-no-dataloader`)

- 분류: `preprocessing-reduction`
- 병목: `dataloader-stall`, `preprocessing-cost`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [PINA-org/PINA](../../analyses/PINA-org__PINA.md)

- 근거: [pina/_src/data/single_batch_data_loader.py · _SingleBatchDataLoader](https://github.com/PINA-org/PINA/blob/cd5143bcc93e36525a7393e7bc64daedcddf8787/pina/_src/data/single_batch_data_loader.py)
- 학습에 쓰는 법: 작은 데이터·콜로케이션 학습에서 DataLoader 오버헤드 제거
- 함정: 데이터셋 크기가 프로세스 수보다 작으면 RuntimeError

