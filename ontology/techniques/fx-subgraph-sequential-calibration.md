# torch.fx 로 모델을 추적해 '순차 대상' 모듈 경계로 부분그래프 분할 (`fx-subgraph-sequential-calibration`)

- 분류: `memory-saving`
- 병목: `developer-time`, `memory-capacity`
- 사용 저장소: 1개

다른 이름: torch.fx 로 모델을 추적해 '순차 대상' 모듈 경계로 부분그래프 분할, 부분그래프 하나씩 보정·압축하고 출력만 다음 부분그래프로 전달(추적 불가 코드는 AST 자동 래핑)

## 사례

### [vllm-project/llm-compressor](../../analyses/vllm-project__llm-compressor.md)

- 근거: [src/llmcompressor/pipelines/sequential/helpers.py · trace_subgraphs / Subgraph](https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/pipelines/sequential/helpers.py), [src/llmcompressor/pipelines/sequential/ast_utils/auto_wrapper.py · AutoWrapper](https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/pipelines/sequential/ast_utils/auto_wrapper.py)
- 학습에 쓰는 법: 모델 구조를 몰라도 그래프 추적으로 층 단위 스트리밍 보정·증류를 자동화
- 함정: 부분그래프 안 OOM 은 handle_sequential_oom 으로 처리

