# deepseek-ai/DualPipe — bidirectional pipeline + zero bubble

## Overview
Reference implementation of the pipeline schedule used for DeepSeek-V3 training. `dualpipe/dualpipe.py` (bidirectional), `dualpipe/dualpipev.py` (V shape, half the devices), `dualpipe/utils.py` (WeightGradStore).

## Bubble and memory comparison (README)
| Method | Bubble | Parameters | Activations | Devices |
|---|---|---|---|---|
| 1F1B | (PP-1)(F+B) | 1× | PP | PP |
| ZB1P | (PP-1)(F+B-2W) | 1× | PP | PP |
| DualPipe | (PP/2-1)(F&B+B-3W) | 2× | PP+1 | PP |
| DualPipeV | (PP/2-1)(F&B+B-3W) | 2× | PP+1 | PP/2 |

## Techniques
1. **8-phase schedule** (`DualPipeV.step`): nF0 → nF0F1 → nB1W1F1 (zero bubble) → main phase nF0B1F1B0 (forward and backward chunks overlap) → nB1F1B0 → nB1B0 → W cleanup. The iteration count of each phase is a closed form in rank.
2. **Simultaneous forward and backward chunks** (`_forward_backward_compute_chunk`): if a module provides `overlapped_forward_backward`, another chunk computes during one chunk's all-to-all (for MoE). Otherwise sequential.
3. **Deferred W** (`WeightGradStore`): with enable_zb, the wgrad closure is put in a queue and executed FIFO in `_weight_chunk`.

## Verification
`examples/example_dualpipev.py` compares loss and gradients against the non-pipeline reference.

## Use in training
A textbook of schedule design that overlaps communication-heavy phases (expert parallelism, remote environment calls) with the computation of other microbatches. The dgrad/wgrad separation is useful for communication overlap even without a pipeline.

## Sources
- https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/README.md
- https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/dualpipev.py
- https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/utils.py
