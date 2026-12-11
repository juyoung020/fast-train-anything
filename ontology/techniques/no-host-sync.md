# 최대 64 스텝 묶음 제출, 발산 검사는 묶음 끝에서, 팬 피드백은 장치에서 (`no-host-sync`)

- 분류: `launch-sync`
- 병목: `activation-memory`, `gpu-idle`, `host-sync`, `launch-overhead`
- 사용 저장소: 10개

다른 이름: .item()/.cpu()/nonzero/CUDA 텐서 print 같은 숨은 동기화 제거 / AMP 오버플로 검사 결과를 noop_flag 장치 메모리로 전달해 다음 커널이 스스로 건너뜀 / epsilon 을 0-d 텐서로 받아 float() 동기화 회피 / 레이블 범위 검사를 torch._assert_async 장치 단언으로(호스트 동기화 없음) / 롤아웃 중 th.no_grad + 행동만 cpu().numpy() / 리셋 마스크→인덱스의 nonzero 동기화를 명시하고 마스크 기반 리셋 훅(None 반환)으로 우회 / 스텝마다 .item() 대신 GPU 누적 후 에폭당 1회 읽기 / 열마다 perm[column].item() (스트림 드레인 + 호스트 블록)을 모듈당 한 번 tolist() 정수 표로 대체 / 청크 손실 누적값을 처음부터 GPU 스칼라로 만들어 청크 루프 중 CPU→GPU 스칼라 복사(호스트 동기화)를 피함, 청크마다 grad 를 바로 계산해 logits 를 남기지 않음 / 최대 64 스텝 묶음 제출, 발산 검사는 묶음 끝에서, 팬 피드백은 장치에서

## 사례

### [DLR-RM/stable-baselines3](../../analyses/DLR-RM__stable-baselines3.md)

- 근거: [stable_baselines3/common/on_policy_algorithm.py · OnPolicyAlgorithm.collect_rollouts](https://github.com/DLR-RM/stable-baselines3/blob/928637704bac7a3334a82c5f01b5f022d514384c/stable_baselines3/common/on_policy_algorithm.py)
- 학습에 쓰는 법: 롤아웃 추론은 no_grad 로 그래프 생성을 막는다.
- 함정: 매 스텝 GPU→CPU 행동 전송은 필수 - 환경이 NumPy 라 동기화 제거 불가

### [InternLM/xtuner](../../analyses/InternLM__xtuner.md)

- 근거: [xtuner/v1/loss/chunk_loss.py · ChunkLoss.forward](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/loss/chunk_loss.py)
- 학습에 쓰는 법: 큰 어휘 LM 헤드 손실에서 메모리와 동기화를 함께 줄인다
- 함정: head_bias 미지원
- 함정: 순방향에서 역전파까지 끝내므로 activation checkpoint 재계산과 섞으면 두 번 계산

```
# A CPU scalar copied to CUDA would synchronize the host before the chunk loop.
accumulated_loss = torch.zeros((), device=device)
...
chunk_grad_input, chunk_grad_weight = grad(chunk_loss, (hidden_states_chunk, head_weight), allow_unused=True)
accumulated_loss.add_(chunk_loss)
```

### [ModelCloud/GPTQModel](../../analyses/ModelCloud__GPTQModel.md)

- 근거: [gptqmodel/quantization/gptq.py · _static_group_of_column](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/quantization/gptq.py)
- 학습에 쓰는 법: 루프 안 .item() 은 루프 밖 한 번의 장치 읽기로

```
# Resolving one column per iteration through ``perm[column].item()`` is an ``aten::_local_scalar_dense``
# call, which on CUDA drains the stream and blocks the host once per column (#5720).
return [int(source_column) // group_size for source_column in static_group_perm.tolist()]
```

### [NVIDIA/apex](../../analyses/NVIDIA__apex.md)

- 근거: [csrc/multi_tensor_apply.cuh · noop_flag](https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/csrc/multi_tensor_apply.cuh)
- 학습에 쓰는 법: 스케일러 inf 검사를 .item() 없이 장치 플래그로

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- 근거: [distributed_shampoo/preconditioner/matrix_functions.py · _matrix_perturbation](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/preconditioner/matrix_functions.py)
- 학습에 쓰는 법: 옵티마이저 내부의 숨은 .item()/비교를 찾아 텐서 연산으로 바꾼다.
- 함정: 텐서 epsilon 을 0 과 비교만 해도 동기화 — 빠른 경로는 파이썬 리터럴 0 일 때만

```
if isinstance(epsilon, (int, float)) and epsilon == 0: return A
return A + epsilon * identity if isinstance(epsilon, Tensor) else A.add(identity, alpha=epsilon)
```

### [isaac-sim/IsaacLab](../../analyses/isaac-sim__IsaacLab.md)

- 근거: [source/isaaclab/isaaclab/envs/direct_rl_env.py · DirectRLEnv._reset_envs_from_buffer (docstring "CUDA environments synchronize while determining the dynamic output size of torch.Tensor.nonzero")](https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/envs/direct_rl_env.py)
- 학습에 쓰는 법: 리셋을 마스크(where) 로 처리하면 매 스텝 GPU→CPU 동기화 1회를 없앤다
- 함정: final_obs 캡처·RTX 리셋 재렌더가 켜져 있으면 인덱스가 필요해 우회 불가

```
reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1).int()
# Tasks with backend-native mask reset support may override this hook and return None
```

### [llnl/professor](../../analyses/llnl__professor.md)

- 근거: [src/professor/mltrainer.py · main (train_loss_gpu, training_losses_gpu)](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- 학습에 쓰는 법: RL/지도 학습 로그 지표(손실·리턴)를 장치 텐서에 누적하고 로그 주기에만 한 번 읽는다.
- 함정: linf 같은 최대값 지표는 torch.maximum 으로 장치에서 누적해야 한다.

```
# Training metrics are accumulated on-GPU during the epoch and
# copied to the host exactly once (after the step loop). This
# avoids a device->host sync on every step, which otherwise
# stalls the pipeline. Values are identical to the per-step sum.
train_loss_gpu += losses["l1-sum"]
...
train_loss = train_loss_gpu.item()
```

### [stanford-cs336/assignment2-systems](../../analyses/stanford-cs336__assignment2-systems.md)

- 근거: [https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html · Avoid unnecessary CPU-GPU synchronization](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- 학습에 쓰는 법: 학습 루프의 로그 출력·조기 종료 판정을 주기적·비동기로

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- 근거: [docs/manual/fluid/gpu.md · Limitations (instability noticed at the end of a chunk of up to 64 steps); fan_partials/fan_update](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/fluid/gpu.md), [crates/lbm/src/backend.rs · Backend::advance](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm/src/backend.rs)
- 학습에 쓰는 법: RL 환경 스텝을 K개씩 묶어 장치에서 돌리고 종료·발산 판정은 묶음 끝 플래그로 한 번만 읽는다.
- 함정: 1만 스텝 미만 실행은 매 스텝 힘 이력을 리드백해 한 제출당 한 스텝 → 처리량이 표의 수치에 한참 못 미침(문서 명시).

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- 근거: [unsloth/kernels/cross_entropy_loss.py · _check_ce_labels](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/cross_entropy_loss.py)
- 학습에 쓰는 법: 손실 입력 검증을 .item() 없이 GPU 에서 해 스텝 파이프라인을 끊지 않는다
- 함정: UNSLOTH_CE_CHECK_LABELS=0 으로 끌 수 있음

```
bad = (labels != -100) & ((labels < 0) | (labels >= vocab_size))
ok = torch.logical_not(bad.any())
torch._assert_async(ok, "Unsloth: cross entropy label out of bounds ...")
```

