# 문서를 이어 붙여 고정 길이 청크로 잘라 매 스텝 같은 형상(패딩 마스크 불필요) (`sequence-packing-fixed-shape`)

- 분류: `preprocessing-reduction`
- 병목: `dataloader-stall`, `preprocessing-cost`, `recompilation`
- 사용 저장소: 1개

## 사례

### [kyegomez/OpenMythos](../../analyses/kyegomez__OpenMythos.md)

- 근거: [training/3b_fine_web_edu.py · dataset __iter__ (rolling buffer)](https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/training/3b_fine_web_edu.py)
- 학습에 쓰는 법: 가변 길이 에피소드·시퀀스를 고정 길이 청크로 묶어 형상 고정(재컴파일·패딩 낭비 제거).

```
Documents are concatenated into a rolling buffer and sliced into fixed-length chunks ...
This keeps every step at the same shape, which under FSDP avoids recompute from
variable-length inputs and removes the need for a pad-aware attention mask.
```

