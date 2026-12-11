# 오프로드 시 NCCL 프로세스 그룹을 파괴하고 재적재 때 재생성(dist.new_group 래핑) (`reloadable-nccl-group`)

- 분류: `gpu-residency`
- 병목: `memory-capacity`
- 사용 저장소: 1개

## 사례

### [THUDM/slime](../../analyses/THUDM__slime.md)

- 근거: [docs/en/blogs/release_v0.1.0.md · How to Offload NCCL (ReloadableProcessGroup)](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/blogs/release_v0.1.0.md)
- 학습에 쓰는 법: 롤아웃 단계 동안 통신 버퍼까지 비워 KV 캐시로 돌린다
- 함정: 반복마다 첫 통신이 그룹 재생성으로 약간 느려짐
- 함정: MoE 다중 병렬 그룹의 NCCL 버퍼가 10GB 넘게 차지할 수 있음

