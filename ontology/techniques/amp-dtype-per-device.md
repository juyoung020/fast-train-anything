# 저정밀 LayerNorm — autocast 끄고 입력을 bf16/fp16 로 내려 LayerNorm 실행(융합 커널과 같은 처리량) (`amp-dtype-per-device`)

- 분류: `precision`
- 병목: `correctness-risk`, `memory-bandwidth`
- 사용 저장소: 2개

다른 이름: CUDA는 fp16+GradScaler, CPU는 bf16(스케일러 없음), MPS는 끔 / 저정밀 LayerNorm — autocast 끄고 입력을 bf16/fp16 로 내려 LayerNorm 실행(융합 커널과 같은 처리량)

## 사례

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- 근거: [pinneapple_neural/trainer/trainer.py · amp_settings](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/trainer.py)
- 학습에 쓰는 법: 장치별 혼합정밀 dtype을 한 곳에서 결정해 같은 설정이 모든 장치에서 돈다.
- 함정: MPS autocast는 연산자별 조용한 후퇴로 재현 불가 측정이 되어 제외

### [mosaicml/composer](../../analyses/mosaicml__composer.md)

- 근거: [composer/algorithms/low_precision_layernorm/low_precision_layernorm.py · LPLayerNorm](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/algorithms/low_precision_layernorm/low_precision_layernorm.py)
- 학습에 쓰는 법: autocast 가 fp32 로 올리는 정규화를 저정밀로.
- 함정: 드물게 손실 스파이크

