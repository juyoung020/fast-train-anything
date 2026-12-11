# 호스트별 논리 입력 피드와 전역 물리 배치를 분리해(InputDispatcher) 일부 호스트만 데이터를 읽고 나머지는 패딩, 모양만 변환 (`logical-physical-batch-dispatch`)

- 분류: `data-pipeline`
- 병목: `dataloader-stall`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [apple/axlearn](../../analyses/apple__axlearn.md)

- 근거: [axlearn/common/input_dispatch.py · BaseInputDispatcher (num_logical_feeds, logical_to_physical_batch)](https://github.com/apple/axlearn/blob/34aed43c1b6e581c4753d06d7cbeedd5010ef26b/axlearn/common/input_dispatch.py)
- 학습에 쓰는 법: 호스트 수가 배치보다 많을 때 모든 호스트가 전처리하지 않게.

