# 양자화로 고정된 코드 외의 연속 파라미터(부호 벡터·스케일·정규화)를 층 단위 → 종단 순으로 미세조정해 층간 상호작용 보정 (`post-quant-finetune-continuous-params`)

- 분류: `quantization`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Cornell-RelaxML/quip-sharp](../../analyses/Cornell-RelaxML__quip-sharp.md)

- 근거: [lib/algo/finetune.py · finetune](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/finetune.py), [quantize_llama/finetune_e2e_llama.py · main](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quantize_llama/finetune_e2e_llama.py)
- 학습에 쓰는 법: 저비트 정책은 이산 코드는 고정하고 소수 연속 파라미터만 증류 손실로 다시 맞춘다
- 함정: --ft_epochs 0 으로 끄면 이전 QuIP# 결과 재현

