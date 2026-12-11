# SWA KV 캐시가 없을 때 마지막 128 토큰만 재계산하고 창을 재생 구간 안으로 자른 근사 SWA 캐시 — 재계산 비용을 문맥 길이와 무관한 상수로 (`swa-bounded-replay`)

- 분류: `kv-cache`
- 병목: `compute-bound`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- 근거: [doc/inference_deployment_qa.md · KV cache hits and recomputation](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md), [deepinfer/model_executor/input_metadata/yoco.py · yoco](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/deepinfer/model_executor/input_metadata/yoco.py)
- 효과: claim: 디코더 SWA replay 로 프리필 총 계산 거의 절반; source: doc/inference_deployment_qa.md; conditions: V4.1, 유지 140 토큰
- 학습에 쓰는 법: 캐시 재구성에 긴 재계산이 필요하면 짧은 꼬리만 근사 재생.
- 함정: 근사이므로 정확도 검증 필요(예제 yoco_equiv.py).

