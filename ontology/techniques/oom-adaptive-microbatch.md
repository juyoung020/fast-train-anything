# device_train_microbatch_size='auto' (`oom-adaptive-microbatch`)

- 분류: `memory-saving`
- 병목: `developer-time`, `memory-capacity`
- 사용 저장소: 1개

다른 이름: device_train_microbatch_size='auto' — CUDA OOM 을 잡아 마이크로배치를 반으로 줄여 같은 스텝 재실행, 다른 랭크 OOM 도 동기화

## 사례

### [mosaicml/composer](../../analyses/mosaicml__composer.md)

- 근거: [composer/trainer/trainer.py · _is_cuda_oom / _adjust_device_train_microbatch_size](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/trainer/trainer.py)
- 학습에 쓰는 법: GPU 별로 최대 마이크로배치를 자동으로 찾는다.
- 함정: FSDP 와 함께면 동기화 훅 재등록 필요(_readd_fsdp_sync_hooks)

