# 데이터와 깃발을 같은 원자 저장 단위에 넣어 펜스 없이 수신 확인(LL·LL128) (`flag-in-data-protocol`)

- 분류: `launch-sync`
- 병목: `host-sync`, `latency-bound`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: LL16(8B 데이터+8B 깃발)·LL8(4B+4B) 패킷을 단일 벡터 저장으로 / 데이터와 깃발을 같은 원자 저장 단위에 넣어 펜스 없이 수신 확인(LL·LL128)

## 사례

### [NVIDIA/nccl](../../analyses/NVIDIA__nccl.md)

- 근거: [src/device/prims_ll.h · Primitives<ProtoLL>::readLL / storeLL](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_ll.h), [src/device/prims_ll128.h · Primitives<ProtoLL128>::recvReduceSendCopy](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_ll128.h)
- 학습에 쓰는 법: 작은 그래디언트·작은 RL 배치처럼 지연이 지배하는 통신은 깃발 동봉 프로토콜(LL)을 강제하거나 기본 선택을 믿는다
- 함정: LL은 16B 저장 중 8B만 데이터라 유효 대역폭 절반(ring.cc 에서 busBw*0.5 로 모델링), LL128 은 120/128 (0.92 계수)
- 함정: LL128 은 128B 저장이 원자적으로 보이는 하드웨어(NVLink 등)에서만 안전, 깃발 반복 순환 시 슬라이스 정리(cleanup) 필요

```
asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
             : "=r"(data1), "=r"(flag1), "=r"(data2), "=r"(flag2) ...);
} while ((flag1 != flag) || (flag2 != flag));
// LL128: 워프 단위 128B 줄, 줄마다 8B 하나가 깃발
needReload |= flagThread && (vr[u + 1] != flag);
} while (__any_sync(WARP_MASK, needReload));
```

### [microsoft/mscclpp](../../analyses/microsoft__mscclpp.md)

- 근거: [include/mscclpp/packet_device.hpp · LL16Packet::write / readOnce, LL8Packet](https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/include/mscclpp/packet_device.hpp)
- 학습에 쓰는 법: 지연형 작은 동기화(보상 통계·정규화 평균 공유)에 깃발 패킷 사용
- 함정: 유효 대역폭 50% — 큰 메시지는 rsag(reduce-scatter+all-gather) 계열로 전환

```
asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(&raw_), "r"(val1), "r"(flag), "r"(val2), "r"(flag));
asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(data.x), "=r"(flag1), "=r"(data.y), "=r"(flag2) ...);
return (flag1 != flag) || (flag2 != flag);
```

