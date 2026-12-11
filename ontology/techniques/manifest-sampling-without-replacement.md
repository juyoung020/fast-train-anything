# manifest 기반으로 샤드를 비복원 샘플링해 체크포인트 단위로 정확한 토큰 수 진행 (`manifest-sampling-without-replacement`)

- 분류: `data-pipeline`
- 병목: `correctness-risk`, `dataloader-stall`
- 사용 저장소: 1개

## 사례

### [mlfoundations/open_lm](../../analyses/mlfoundations__open_lm.md)

- 근거: [open_lm/data.py · get_wds_dataset](https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/data.py), [README.md · Dataset manifest](https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/README.md)
- 학습에 쓰는 법: 재개 시 같은 데이터를 다시 보지 않도록 샤드 소비를 결정적으로 관리.

