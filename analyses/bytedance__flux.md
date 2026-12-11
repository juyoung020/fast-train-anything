# bytedance/flux — 통신을 GEMM 커널 안으로 (FLUX · Comet)

## 개요
ByteDance Seed 의 TP/EP 통신 겹치기 라이브러리. CUTLASS 2.x(sm80/89)·3.x(sm90) GEMM 의 타일 스케줄러와 에필로그를 고쳐 AllGather·ReduceScatter·MoE scatter/gather·all-to-all 전치를 GEMM 과 한 커널에서 타일 단위로 겹친다. 논문 FLUX(arXiv 2406.06858), Comet(arXiv 2502.19811, MLSys25).

## 속도 주장
| 경우 | torch+nccl | Flux | 조건 |
|---|---|---|---|
| AG+GEMM | 16.946 ms | 5.903 ms | L20 x8 PCIe, TP8, M4096 K12288 N49152 fp16 |
| GEMM+RS | 17.664 ms | 5.730 ms | 같음 |
| MoE layer0 | 4.702 ms | 1.146 ms | H800 x8, TP8, 32E top4 |
| MoE layer1 | 10.452 ms | 1.863 ms | 같음 |
기준선은 문서 스스로 "naive torch" 라고 밝힘.

## 기법
1. **내 조각부터 타일 회전** (`src/ag_gemm/sm90_all_gather_gemm_tile_scheduler.hpp`): 지속형 타일 스케줄러가 준 M 타일 번호에 `problem_blocks_m_offset`(내 랭크 시작 행)을 더해 모듈로. 자기 데이터 타일부터 계산하고, 원격 조각은 도착하는 순서대로. 다중 노드는 4x4 표(`nodes_swizzle`)로 노드마다 시작점을 엇갈려 같은 원격 랭크로 몰리지 않게.
2. **청크 플래그 스핀** (`include/flux/cuda/system_barrier.hpp`): `ld.global.acquire.sys` 스핀(스레드 0만) + `fence.acq_rel.sys; red.relaxed.sys.global.add`. 복사는 다른 스트림의 복사 엔진(cudaMemcpy)이 하고 SM 은 쓰지 않음.
3. **에필로그 reduce-scatter**: 타일이 끝나면 결과를 담당 랭크 버퍼로 바로 원격 저장(벡터화 판 별도). PCIe 는 전용 swizzle·ring reduce.
4. **Comet MoE**: layer0 은 M 축, layer1 은 N 축으로 타일을 재배치해 통신 시작을 앞당기고, Hopper 지속 워프 특화 커널에선 에필로그 원격 I/O 가 TMA/MMA 파이프라인에 거품을 넣으므로 통신 전용 CTA(`gather_rs_ctas`≈26)를 수평 융합.
5. **튜닝**: `--tune` 이 상위 5개 설정을 측정하고 C++ 등록 코드를 출력, GPU·TP·노드별 설정 파일로 고정.

## 학습에 쓰는 법
TP 가 있는 LLM 학습에서 column-parallel GEMM 앞 all-gather, row-parallel GEMM 뒤 reduce-scatter 를 Flux op 로 바꾸면 통신 시간이 GEMM 뒤에 숨는다. MoE 는 layer0/1 을 각각 한 커널로.

## 반면교사
- 기준선 torch 구현이 최적화되지 않아 배수가 커 보임.
- Hopper 에서 에필로그에 원격 쓰기를 넣으면 오히려 파이프라인이 끊긴다(별도 CTA 필요).

## 출처
- https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/ag_gemm/sm90_all_gather_gemm_tile_scheduler.hpp
- https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/system_barrier.hpp
- https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/docs/design.md
- https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/docs/performance.md
- https://arxiv.org/abs/2406.06858 , https://arxiv.org/abs/2502.19811
