# 기울기 누적 중간 스텝은 DDP no_sync 로 all-reduce 생략 (`ddp-no-sync-grad-accumulation`)

- 분류: `communication-overlap`
- 병목: `communication`, `host-sync`
- 사용 저장소: 6개

다른 이름: accumulate() 가 step % num_steps 로 sync_gradients 를 정하고, 동기화가 필요 없는 마이크로배치는 DDP no_sync / FSDP2 set_requires_gradient_sync(False) 로 all-reduce 생략 / 그래디언트 누적 중 마지막 마이크로배치에서만 DP 기울기 동기화(no_sync / set_requires_gradient_sync) / 기울기 누적 N-1번은 no_sync()로 all-reduce 생략 / 기울기 누적 중 마지막 마이크로배치 외엔 FSDP no_sync / 기울기 누적 중 마지막 마이크로스텝만 require_backward_grad_sync=True / 기울기 누적 중간 스텝은 DDP no_sync 로 all-reduce 생략

## 사례

### [huggingface/accelerate](../../analyses/huggingface__accelerate.md)

- 근거: [src/accelerate/accelerator.py · Accelerator.accumulate / _do_sync / no_sync](https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/accelerator.py)
- 학습에 쓰는 법: 기울기 누적 k 회마다 한 번만 통신 — 통신이 병목인 다중 GPU 파인튜닝
- 함정: sync_each_batch=True 면 메모리는 아끼지만 통신 생략 이득이 사라짐
- 함정: 데이터로더 마지막 배치에서는 누적 도중이라도 강제 동기화(end_of_dataloader)

```
self.gradient_state._set_sync_gradients((self.step % self.gradient_state.num_steps) == 0)
...
if self.is_fsdp2:
    model.set_requires_gradient_sync(False)
```

### [karpathy/nanoGPT](../../analyses/karpathy__nanoGPT.md)

- 근거: [train.py · model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py)
- 학습에 쓰는 법: 누적 스텝 수만큼 all-reduce 횟수 절감.
- 함정: 공식 방법은 no_sync() 컨텍스트 — 직접 플래그 설정은 내부 속성 의존(주석).

### [llnl/professor](../../analyses/llnl__professor.md)

- 근거: [src/professor/mltrainer.py · main (should_update_weights, model.no_sync)](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- 학습에 쓰는 법: 큰 유효 배치를 여러 마이크로배치로 나눌 때 마지막 마이크로배치에서만 통신한다.
- 함정: 에폭 끝 자투리 그룹은 accumulation_group_size 로 나눠야 평균이 맞다(코드가 처리함).

```
sync_context = contextlib.nullcontext()
if not should_update_weights:
    sync_context = model.no_sync()
with sync_context:
    ...
    scaled_loss = loss / accumulation_group_size
    scaled_loss.backward()
```

### [mlfoundations/open_lm](../../analyses/mlfoundations__open_lm.md)

- 근거: [open_lm/train.py · train_one_epoch](https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/train.py)
- 학습에 쓰는 법: 누적 단계마다 reduce-scatter 하지 않는다.
- 함정: FSDP no_sync 는 샤딩되지 않은 기울기를 보관해 메모리가 늘어남

```
if isinstance(model, FSDP) and ii != args.accum_freq - 1:
    maybe_no_sync = model.no_sync
```

### [stanford-cs336/assignment2-systems](../../analyses/stanford-cs336__assignment2-systems.md)

- 근거: [https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html · Skip unnecessary all-reduce if training with DistributedDataParallel and gradient accumulation](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- 학습에 쓰는 법: 큰 유효 배치 RL 업데이트에서 통신 횟수 감소
- 함정: 누적 단계가 너무 많으면 학습 자체가 느려짐 — HF: GPU에 맞는 최대 배치를 먼저(1x64보다 4x16)

### [verl-project/verl](../../analyses/verl-project__verl.md)

- 근거: [docs/perf/perf_tuning.rst · Reduce FSDP gradient synchronization during gradient accumulation](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/perf_tuning.rst)
- 효과: claim: M 개 마이크로배치당 기울기 동기화 M 회 → 1 회, 수치적으로 동일; source: docs/perf/perf_tuning.rst; conditions: FSDP1/FSDP2
- 학습에 쓰는 법: 마이크로배치가 많은 PPO 업데이트에서 reduce-scatter 횟수를 줄인다
- 함정: 비샤딩 기울기를 마지막까지 들고 있어 피크 메모리가 크게 증가할 수 있음

