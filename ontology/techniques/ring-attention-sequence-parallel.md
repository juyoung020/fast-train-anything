# zigzag 링 어텐션 — 각 rank 가 앞·뒤 반쪽 블록을 가져 인과 부하를 맞추고, 블록 결과를 시그모이드 형 안정 공식으로 out/lse 누적, KV 송수신을 계산과 겹침 (`ring-attention-sequence-parallel`)

- 분류: `parallelism-model`
- 병목: `activation-memory`, `communication`, `load-imbalance`, `memory-capacity`
- 사용 저장소: 3개

다른 이름: CP 링 어텐션 — K/V 블록을 이웃과 send_recv 하며 블록별 (out, lse)를 log-sum-exp 식으로 병합 / HF flash attention 을 링 어텐션으로 교체해 긴 시퀀스를 GPU 들에 나눠 처리 / zigzag 링 어텐션 — 각 rank 가 앞·뒤 반쪽 블록을 가져 인과 부하를 맞추고, 블록 결과를 시그모이드 형 안정 공식으로 out/lse 누적, KV 송수신을 계산과 겹침

## 사례

### [OpenRLHF/OpenRLHF](../../analyses/OpenRLHF__OpenRLHF.md)

- 근거: [openrlhf/models/ring_attn_utils.py · substitute_hf_flash_attn](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/models/ring_attn_utils.py)
- 학습에 쓰는 법: 긴 추론 응답 RL 에서 한 시퀀스 활성 메모리를 링 그룹 크기로 나눈다
- 함정: ring_flash_attn 버전과 transformers 버전 시그니처 불일치를 패치로 메움

```
hf_flash_attn._flash_attention_forward = hf_adapter.create_ring_flash_attention_forward(group, heads_k_stride)[-1]
ALL_ATTENTION_FUNCTIONS["flash_attention_2"] = hf_adapter.flash_attention_forward
```

### [huggingface/picotron](../../analyses/huggingface__picotron.md)

- 근거: [picotron/context_parallel/context_parallel.py · ring_attention / update_out_and_lse](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/context_parallel/context_parallel.py)
- 학습에 쓰는 법: 긴 시퀀스를 GPU 여러 장에 나눌 때 softmax를 블록 단위로 정확히 합치는 공식.
- 함정: 다음 블록 send_recv를 현재 블록 계산 전에 띄워야 통신이 숨는다.

```
# new_lse = lse + torch.log(1 + torch.exp(block_lse - lse))
# out = torch.exp(lse - new_lse) * out + torch.exp(block_lse - new_lse) * block_out
```

### [modelscope/ms-swift](../../analyses/modelscope__ms-swift.md)

- 근거: [swift/sequence_parallel/zigzag_ring_attn.py · update_out_and_lse / zigzag_ring_flash_attn_varlen_forward / get_half_index](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/sequence_parallel/zigzag_ring_attn.py)
- 학습에 쓰는 법: Ulysses 로 못 나누는 남은 SP 배수를 링으로 처리해 수십만 토큰 시퀀스를 학습
- 함정: lse 를 exp 로 되돌리지 않고 sigmoid/logsigmoid 로만 갱신해야 fp32 에서도 오버플로가 없음
- 함정: 패딩 반쪽의 lse 는 -1e5 로 채워 누적에 기여하지 않게 함
- 함정: varlen(cu_seqlens) 을 시퀀스마다 앞/뒤 반쪽 인덱스로 쪼개야 해 인덱싱 비용이 생김

```
out = out - F.sigmoid(block_lse - lse) * (out - block_out)
lse = lse - F.logsigmoid(lse - block_lse)
...
if step + 1 != comm.world_size:
    next_k, next_v = comm.send_recv_kv(k, v)
```

