# 스트리밍 출력에서 구분자를 증분 KMP 로 청크 경계 넘어 매칭, 불완전 UTF-8 은 버퍼 — 앞 텍스트 재스캔 없음 (`incremental-kmp-stream-parse`)

- 분류: `postprocessing-reduction`
- 병목: `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/deepseek-recipe](../../analyses/deepseek-ai__deepseek-recipe.md)

- 근거: [https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md · How is streaming output parsed?](https://github.com/deepseek-ai/deepseek-recipe/blob/935817c66f5d6e64838f419692545f06787e485f/https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md)
- 학습에 쓰는 법: 롤아웃 출력 파싱(보상 계산 전)을 증분으로.

