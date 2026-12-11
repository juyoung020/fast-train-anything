# 토큰화·셔플·고정 길이 패킹을 학습 전에 Ray 로 끝내 tar 샤드로 저장, 학습 루프는 읽기만 (`offline-pretokenize-shuffle-shards`)

- 분류: `preprocessing-reduction`
- 병목: `dataloader-stall`, `gpu-idle`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [mlfoundations/open_lm](../../analyses/mlfoundations__open_lm.md)

- 근거: [open_lm/datapreprocess/ray/tokenize_shuffle.py · BufferedShardWriter](https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/datapreprocess/ray/tokenize_shuffle.py), [open_lm/utils/make_wds_manifest.py · main](https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/utils/make_wds_manifest.py)
- 학습에 쓰는 법: 텍스트·궤적 데이터를 학습할 때 토큰화·패킹을 GPU 학습 프로세스 밖에서 한 번만 해 데이터로더가 GPU 를 굶기지 않게.
- 함정: 샤드별 시퀀스 수를 manifest.jsonl 로 기록해 두면 학습 중 데이터셋 크기 계산을 위해 tar 를 훑지 않아도 됨
- 함정: 버퍼가 buffer_size(1024) 차야 flush — 전역 셔플 품질은 Ray random_shuffle 과 버퍼 크기에 의존

