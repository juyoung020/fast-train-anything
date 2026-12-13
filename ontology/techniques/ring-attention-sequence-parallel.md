# Zigzag ring attention: each rank holds a front and back half block to balance causal load (`ring-attention-sequence-parallel`)

- Category: `parallelism-model`
- Bottleneck: `activation-memory`, `communication`, `load-imbalance`, `memory-capacity`
- Repositories: 3

Also known as: CP ring attention — send_recv K/V blocks with neighbors and merge per-block (out, lse) via log-sum-exp / Replace HF flash attention with ring attention to process long sequences split across GPUs / Zigzag ring attention - each rank holds front and back half blocks to balance the causal load, accumulates block results into out/lse with a sigmoid-form stable formula, and overlaps KV send/receive with compute

## Cases

### [OpenRLHF/OpenRLHF](../../analyses/OpenRLHF__OpenRLHF.md)

- Evidence: [openrlhf/models/ring_attn_utils.py · substitute_hf_flash_attn](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/models/ring_attn_utils.py)
- Use in training: In long-reasoning-response RL, divide one sequence's activation memory by the ring group size
- Pitfalls: Patch fills the signature mismatch between ring_flash_attn and transformers versions

```
hf_flash_attn._flash_attention_forward = hf_adapter.create_ring_flash_attention_forward(group, heads_k_stride)[-1]
ALL_ATTENTION_FUNCTIONS["flash_attention_2"] = hf_adapter.flash_attention_forward
```

### [huggingface/picotron](../../analyses/huggingface__picotron.md)

- Evidence: [picotron/context_parallel/context_parallel.py · ring_attention / update_out_and_lse](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/context_parallel/context_parallel.py)
- Use in training: Exact formula to combine softmax blockwise when splitting long sequences across GPUs.
- Pitfalls: Launch the next block's send_recv before computing the current block to hide communication.

```
# new_lse = lse + torch.log(1 + torch.exp(block_lse - lse))
# out = torch.exp(lse - new_lse) * out + torch.exp(block_lse - new_lse) * block_out
```

### [modelscope/ms-swift](../../analyses/modelscope__ms-swift.md)

- Evidence: [swift/sequence_parallel/zigzag_ring_attn.py · update_out_and_lse / zigzag_ring_flash_attn_varlen_forward / get_half_index](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/sequence_parallel/zigzag_ring_attn.py)
- Use in training: Handle the leftover SP multiple that Ulysses cannot split with a ring to train sequences of hundreds of thousands of tokens
- Pitfalls: lse must be updated only with sigmoid/logsigmoid without converting back through exp to avoid overflow even in fp32
- Pitfalls: The lse of the padded half is filled with -1e5 so it does not contribute to the accumulation
- Pitfalls: varlen (cu_seqlens) must be split per sequence into front/back half indices, which adds indexing cost

```
out = out - F.sigmoid(block_lse - lse) * (out - block_out)
lse = lse - F.logsigmoid(lse - block_lse)
...
if step + 1 != comm.world_size:
    next_k, next_v = comm.send_recv_kv(k, v)
```

