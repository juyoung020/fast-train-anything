# 배치 쓰기를 하나의 버전으로 묶어 작은 객체 수천 개 대신 큰 데이터 파일+B+트리 인덱스로 (`ocdbt-aggregated-checkpoint-files`)

- 분류: `data-pipeline`
- 병목: `network-bandwidth`, `serialization`
- 사용 저장소: 1개

## 사례

### [google/tensorstore](../../analyses/google__tensorstore.md)

- 근거: [tensorstore/kvstore/ocdbt/index.rst · OCDBT concepts](https://github.com/google/tensorstore/blob/7b7b6b1d427907b854a6d16158caa41a3d9a83e8/tensorstore/kvstore/ocdbt/index.rst), [tensorstore/kvstore/ocdbt/btree_writer.h · BtreeWriter](https://github.com/google/tensorstore/blob/7b7b6b1d427907b854a6d16158caa41a3d9a83e8/tensorstore/kvstore/ocdbt/btree_writer.h)
- 학습에 쓰는 법: 체크포인트 저장 QPS·지연 감소

