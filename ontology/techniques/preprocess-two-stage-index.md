# 1단계(SIMD) 에서 구조 문자 위치 색인만 만들고 2단계에서 색인을 따라 해석, ondemand 는 필요한 필드만 지연 파싱 (`preprocess-two-stage-index`)

- 분류: `preprocessing-reduction`
- 병목: `dataloader-stall`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [simdjson/simdjson](../../analyses/simdjson__simdjson.md)

- 근거: [src/generic/stage1/json_structural_indexer.h · json_structural_indexer](https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/src/generic/stage1/json_structural_indexer.h)
- 학습에 쓰는 법: 데이터셋 레코드에서 쓰는 필드만 지연 파싱해 데이터로더 CPU 시간 축소

