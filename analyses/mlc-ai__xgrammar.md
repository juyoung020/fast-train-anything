# mlc-ai/xgrammar — structured generation engine

Based on commit e9413e1acf88f24c28e11cc9f31862b8411ae19f. Relevance is partial. A repository for constrained decoding (JSON schema, EBNF, regex) used in LLM serving; the point that connects directly to training speed is "how to cut the per-step CPU preprocessing and postprocessing so the GPU does not wait".

## Structure
- `cpp/grammar_compiler.cc`: compiles a grammar into a pushdown automaton and precomputes token masks per parser state.
- `cpp/compiled_grammar_impl.h`: `AdaptiveTokenMask` structure.
- `cpp/grammar_matcher.cc`: advances the state at decode time and fills the bitmask.
- `python/xgrammar/kernels/apply_token_bitmask_inplace_cuda.cu`: a CUDA kernel that applies the bitmask to the logits in place.

## Key techniques
1. **Adaptive token mask cache**
   - The vocabulary is split into three sets at each parser state.
     - Accepted: tokens whose permission is decided from that state alone.
     - Rejected: tokens whose prohibition is decided from that state alone.
     - Uncertain: tokens that can be judged only by looking at states higher on the stack.
   - The storage format picks whichever of the three uses the least memory.
     - kAccepted: store only the accepted list.
     - kRejected: store only the rejected list.
     - kAcceptedBitset: store the accepted set as a bitset.
   - At run time only uncertain tokens are actually matched, so the per-step CPU cost is proportional to the number of uncertain tokens, not the vocabulary size.
2. **Sorted vocabulary + LCP reuse**
   - The vocabulary is sorted lexicographically, and the longest common prefix (LCP) with the previous token reuses the match result as is.
   - If the prefix differs, only that length is rolled back with `PopLastStates`.
   - If the previous token was already rejected at a position shorter than the LCP, the current token is also rejected right away without matching.
3. **Packed-bitmask GPU application kernel**
   - The mask is sent packed at 1 bit per token, and each thread processes the logits in 128-bit units.
   - If a whole group is allowed, the logits are neither read nor written.
   - If a whole group is forbidden, the logits are not read and a group of -inf is written at once.
   - Only when mixed are they loaded into registers and handled element by element.
   - An argument `indices` selects only the batch rows that need a mask.
4. When integrated into an engine, mask generation (CPU) runs overlapped with the GPU forward pass. The premise is that thanks to the adaptive cache, mask generation finishes sooner than the forward pass.

## Threads and synchronization
The grammar compiler creates a ThreadPool and mutex only when `max_threads>1`. The single-thread path has no synchronization cost at all (designed for WebAssembly compatibility).

## Training application
- Directly usable in discrete-action RL where valid actions are determined per state (games, tool calls).
  - Precompute the set of valid actions per state.
  - Pack the mask into bits to reduce H2D transfer (1/8 of a bool tensor, 1/32 of int32).
  - Mask in place on the GPU.
- In RL rollouts of LLM agents that produce formatted output, it is the key path that stops constrained-decoding cost from spilling into GPU idle time.

## Verification and measurement
- The repository has mask-correctness tests in `tests/python` (43 files).
- No speed numbers were checked directly in this analysis (effect: null).
