# rayon 병렬과 순차 폴백(wasm 스레드 없음)을 헬퍼 두 개에 몰아 한 코드 경로로, 원소별 연산만 통과시켜 결과 동일 (`unified-par-layer`)

- 분류: `cpu-parallel`
- 병목: `correctness-risk`, `developer-time`
- 사용 저장소: 1개

## 사례

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- 근거: [crates/filasim-core/src/par.rs · each_chunk_mut / axpy / xpby / dot (NODE_CHUNK 단위 청크)](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/par.rs)
- 학습에 쓰는 법: CPU/WASM·스레드 유무가 다른 빌드에서 같은 결과를 보장하는 병렬 추상층.
- 함정: 리덕션은 이 헬퍼를 거치지 않는다(병렬과 순차의 비트 동일을 지키려고)

