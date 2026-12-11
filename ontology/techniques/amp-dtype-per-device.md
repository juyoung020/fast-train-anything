# CUDA는 fp16+GradScaler, CPU는 bf16(스케일러 없음), MPS는 끔 (`amp-dtype-per-device`)

- 분류: `precision`
- 병목: `correctness-risk`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- 근거: [pinneapple_neural/trainer/trainer.py · amp_settings](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/trainer.py)
- 학습에 쓰는 법: 장치별 혼합정밀 dtype을 한 곳에서 결정해 같은 설정이 모든 장치에서 돈다.
- 함정: MPS autocast는 연산자별 조용한 후퇴로 재현 불가 측정이 되어 제외

