# Above the eager threshold, RTS/RTR handshake then remote GET/PUT zero-copy; direct pointer copy in the same address space (`rendezvous-zero-copy`)

- Category: `data-pipeline`
- Bottleneck: `memory-bandwidth`, `memory-roundtrip`
- Repositories: 1

Also known as: Above the eager threshold, do an RTS/RTR handshake then remote GET/PUT zero-copy, or a direct pointer copy within the same address space

## Cases

### [openucx/ucx](../../analyses/openucx__ucx.md)

- Evidence: [src/ucp/rndv/AGENTS.md · Algorithm Map (rndv_get / rndv_put / rndv_ppln / rndv_rkey_ptr)](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucp/rndv/AGENTS.md), [src/ucp/rndv/rndv_ppln.c · pipelined rndv (overlapping GPU staging copies and network transfer in pieces)](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucp/rndv/rndv_ppln.c)
- Use in training: Pass large tensors between processes via shared memory/IPC handles instead of copies, and overlap GPU<->NIC with a piece pipeline
- Pitfalls: The docs say the direct pointer (rkey_ptr) is cheapest - preferred when shared memory and CUDA IPC are possible
- Pitfalls: Returning a GPU staging piece directly with mpool_put skips the flow-control wake-up, so the request waits forever (docs warning)

