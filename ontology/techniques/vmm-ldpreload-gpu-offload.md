# LD_PRELOAD 로 캐싱 할당자의 cudaMalloc/cudaFree 를 CUDA VMM API 로 바꿔 학습 프로세스 GPU 메모리를 통째로 해제·복원 (`vmm-ldpreload-gpu-offload`)

- 분류: `gpu-residency`
- 병목: `kv-cache-memory`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [THUDM/slime](../../analyses/THUDM__slime.md)

- 근거: [docs/en/blogs/release_v0.1.0.md · How to Offload GPU Tensors Generically (torch_memory_saver)](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/blogs/release_v0.1.0.md)
- 효과: claim: Megatron 잔여 메모리 15-18GB → 3-5GB, mem_fraction 0.7-0.8 가능; source: docs/en/blogs/release_v0.1.0.md; conditions: MoE, NCCL 오프로드 포함
- 학습에 쓰는 법: 학습과 생성이 같은 GPU 를 교대로 쓸 때 텐서 참조를 일일이 찾지 않고 물리 메모리만 내린다
- 함정: CUDAPluggableAllocator 로 전체를 대체하면 캐싱이 없어 단편화·OOM → cudaMalloc 계층만 교체
- 함정: VMM 과 cudaIPC(cudaIpcGetMemHandle)는 호환 안 됨 → IPC 가중치 공유·DeepEP 시 끔

