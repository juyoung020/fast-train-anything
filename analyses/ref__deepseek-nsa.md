# Native Sparse Attention (arXiv 2502.11089)
Source: https://arxiv.org/abs/2502.11089
- Three branches: compression (l=32, stride 16), selection (blocks of 64, 16 of them = 1 initial + 2 local included), and a sliding window of 512. Trainable from scratch.
- Triton kernel: loads all query heads of a GQA group into SRAM together (sharing the selected KV blocks), the grid is the query position, and the inner loop is over selected blocks.
- 64k: forward 9.0x, backward 6.0x (versus FA2, measured). The 11.6x for decode is an expectation based on memory access volume (65,536→5,632 tokens).
