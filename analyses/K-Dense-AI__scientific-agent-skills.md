# K-Dense-AI/scientific-agent-skills 분석 (relevance: partial)
과학 에이전트 스킬 177개(커밋 `06ce43d`). 관련 있는 것은 `skills/optimize-for-gpu` 하나.

## 기법(방법론)
1. **가장 덜 침습적인 층부터** — 가속 모드(cudf.pandas, cuml.accel) → 네이티브 → 커스텀 커널. PyTorch/JAX 코드는 그 안에서(호스트 왕복 제거·컴파일·혼합정밀·배치).
2. **계약·기준선 먼저** — 대표 입력·허용오차, 전체 경로 측정, 장비·버전 기록.
3. **동기화 벤치** — 워밍업 후 `cupyx.profiler.benchmark(n_warmup=10, n_repeat=100)`, 피크 메모리, 풀 보유 메모리 구분.
4. **근사 알고리즘은 정확도 함께**(recall@k).
5. **문서 코드 회귀 테스트** `tests/optimize-for-gpu/test_documented_algorithms.py`.

## 학습 고속화 스킬에 주는 시사점
training-fast-anything 스킬의 절차 골격(계약→측정→적합성→최소 침습→검증→벤치)과 문서 예제 CI 테스트 방식이 그대로 참고된다.

## 출처
- https://github.com/K-Dense-AI/scientific-agent-skills/blob/06ce43d059369d7e1d7c3dad9f9df57c120f9368/skills/optimize-for-gpu/SKILL.md
- https://github.com/K-Dense-AI/scientific-agent-skills/blob/06ce43d059369d7e1d7c3dad9f9df57c120f9368/tests/optimize-for-gpu/test_documented_algorithms.py
