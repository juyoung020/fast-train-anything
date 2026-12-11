# vllm-project/llm-compressor

## 개요
vLLM 배포용 압축 도구. 수정자 레시피(GPTQ·AWQ·SmoothQuant·SpinQuant/QuIP 회전·AutoRound·가지치기)를 조합하고 순차 파이프라인으로 층별 보정. AutoAWQ(2025-05 보관)의 AWQ 가 여기로 이관.

## 속도 주장
저장소 수치 없음.

## 기법
### 1. AWQ 스케일 탐색 (`modifiers/transform/awq/base.py::_compute_best_scale`)
s = x_mean^r / w_mean^(1-r), 정규화 s/√(max·min), r 격자 20점. 후보마다 W←Q(W·s)/s 로 바꾸고 부모 모듈을 다시 돌려 FP16 출력과 MSE. 관측기 통계는 후보마다 초기화.

### 2. 오프로드 중간값 비동기 프리페치 (`pipelines/cache.py::iter_prefetch`)
```python
self._prefetch_stream = torch.Stream()          # null 스트림이면 직렬화됨
future = executor.submit(_fetch_and_record, i+1) # 스레드 1개
compute_stream.wait_event(event); self._record_stream(current, compute_stream)
```
핀 메모리 + non_blocking + 전용 스트림 + 이벤트. MPS 는 동기 폴백.

### 3. fx 부분그래프 순차 보정 (`pipelines/sequential/helpers.py`)
torch.fx 로 추적해 순차 대상 모듈 경계로 자르고 하나씩 보정. 추적 불가 코드는 AST 자동 래핑(`AutoWrapper`).

### 4. 후보 일괄 평가 커널 (`observers/grid_search.py`)
클리핑 축소율 후보를 Triton 커널 하나에서. 작은 그룹은 프로그램당 여러 그룹(packed), 큰 그룹은 split + reduce.

## 학습에 쓰는 법
- GPU 에 안 들어가는 리플레이/보정 버퍼: 핀 메모리 + 전용 H2D 스트림 + 스레드 1개 프리페치.
- 후보 평가 루프(스케일·하이퍼파라미터 격자)는 후보 축을 커널 안으로.

## 반면교사
두 스레드가 null 스트림을 같이 쓰면 겹침이 사라진다(주석).

## 출처
- https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/modifiers/transform/awq/base.py
- https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/pipelines/cache.py
- https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/pipelines/sequential/helpers.py
- https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/observers/grid_search.py
