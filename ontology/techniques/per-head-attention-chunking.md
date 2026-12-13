# Per-head attention chunked by 512 query tokens (SPLIT_EINSUM_V2), falls back to v1 when short (`per-head-attention-chunking`)

- Category: `memory-saving`
- Bottleneck: `cache-miss`, `memory-capacity`
- Repositories: 2

Also known as: Per-head + query-sequence 512-chunk attention (SPLIT_EINSUM_V2), falls back to v1 when short / Split multi-head attention into per-head einsums, breaking large intermediates into small pieces

## Cases

### [apple-aiml-research/ml-ane-transformers](../../analyses/apple-aiml-research__ml-ane-transformers.md)

- Evidence: [ane_transformers/reference/multihead_attention.py · MultiHeadAttention._attention_fn](https://github.com/apple-aiml-research/ml-ane-transformers/blob/590eb35913622cdef217ebc5329047aab389ac98/ane_transformers/reference/multihead_attention.py)
- Use in training: On low-memory accelerators, split attention intermediate matrices per head to stay within L2/SRAM
- Pitfalls: Transpose K only once; many reshapes/transposes cause copies on ANE

```
# Principle 2: Chunking Large Intermediate Tensors
mh_q = q.split(self.d_qk // self.n_head, dim=1)
# Principle 3: Minimizing Memory Copies
mh_k = k.transpose(1, 3).split(self.d_qk // self.n_head, dim=3)
attn_weights = [torch.einsum('bchq,bkhc->bkhq', [qi, ki]) * self.q_normalize_fact
                for qi, ki in zip(mh_q, mh_k)]
```

### [apple-aiml-research/ml-stable-diffusion](../../analyses/apple-aiml-research__ml-stable-diffusion.md)

- Evidence: [python_coreml_stable_diffusion/attention.py · split_einsum_v2](https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/python_coreml_stable_diffusion/attention.py)
- Use in training: When the attention intermediate matrix (S x S) exceeds accelerator SRAM, compute in query-axis chunks
- Pitfalls: Slightly slower on GPU (docstring "Marginally slower on GPU"); attention implementation must be chosen per device

```
CHUNK_SIZE = 512
num_chunks = query_seq_length // CHUNK_SIZE
if num_chunks == 0:
    return split_einsum(q, k, v, mask, heads, dim_head)
mh_q_chunked = [[h_q[..., c*CHUNK_SIZE:(c+1)*CHUNK_SIZE] for c in range(num_chunks)]
                for h_q in mh_q]
```

