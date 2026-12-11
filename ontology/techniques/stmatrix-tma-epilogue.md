# 누산기를 stmatrix로 패딩된 공유메모리에 쓰고 TMA 대량 저장 (`stmatrix-tma-epilogue`)

- 분류: `memory-layout`
- 병목: `host-sync`, `memory-bandwidth`, `uncoalesced-access`
- 사용 저장소: 1개

## 사례

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- 근거: [h100/matmul/matmul_12.cuh · stmatrix.sync.aligned.m8n8.x4.trans / store_async](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_12.cuh)
- 학습에 쓰는 법: 출력이 큰 커널의 에필로그를 레지스터→smem→TMA로 바꿔 스레드별 산발 저장을 없앤다
- 함정: 소비자당 8원소 패딩(B_WG_M+8)으로 뱅크 충돌 회피
- 함정: named barrier(bar.sync id,128)로 워프그룹만 동기화

```
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 [%0], {%1, %2, %3, %4};" ...);
asm volatile("bar.sync %0, 128;\n" ::"r"(wg_idx + 2) : "memory");
if (tid == 0) { store_async(&tensorMapC, block_sC, ...); asm volatile("cp.async.bulk.commit_group;"); }
```

