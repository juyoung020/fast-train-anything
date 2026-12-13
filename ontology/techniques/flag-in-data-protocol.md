# Put data and flags in the same atomic store unit for fence-free receive confirmation (LL, LL128) (`flag-in-data-protocol`)

- Category: `launch-sync`
- Bottleneck: `host-sync`, `latency-bound`
- Repositories: 2

Also known as: LL16 (8B data + 8B flag) and LL8 (4B + 4B) packets as a single vector store / Put data and flag in the same atomic store unit so reception is confirmed without fences (LL, LL128)

## Cases

### [NVIDIA/nccl](../../analyses/NVIDIA__nccl.md)

- Evidence: [src/device/prims_ll.h · Primitives<ProtoLL>::readLL / storeLL](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_ll.h), [src/device/prims_ll128.h · Primitives<ProtoLL128>::recvReduceSendCopy](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/prims_ll128.h)
- Use in training: For latency-dominated communication such as small gradients and small RL batches, force the flag-bundled protocol (LL) or trust the default selection
- Pitfalls: LL stores only 8B of data in each 16B store so effective bandwidth is halved (modeled as busBw*0.5 in ring.cc), LL128 is 120/128 (0.92 factor)
- Pitfalls: LL128 is safe only on hardware where a 128B store appears atomic (NVLink etc.), and slice cleanup is needed when the flag cycles repeatedly

```
asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
             : "=r"(data1), "=r"(flag1), "=r"(data2), "=r"(flag2) ...);
} while ((flag1 != flag) || (flag2 != flag));
// LL128: 128B line per warp, one 8B in each line is the flag
needReload |= flagThread && (vr[u + 1] != flag);
} while (__any_sync(WARP_MASK, needReload));
```

### [microsoft/mscclpp](../../analyses/microsoft__mscclpp.md)

- Evidence: [include/mscclpp/packet_device.hpp · LL16Packet::write / readOnce, LL8Packet](https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/include/mscclpp/packet_device.hpp)
- Use in training: Use flag packets for latency-bound small synchronizations (sharing reward statistics, normalization means)
- Pitfalls: Effective bandwidth 50% - switch to the rsag (reduce-scatter+all-gather) family for large messages

```
asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(&raw_), "r"(val1), "r"(flag), "r"(val2), "r"(flag));
asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(data.x), "=r"(flag1), "=r"(data.y), "=r"(flag2) ...);
return (flag1 != flag) || (flag2 != flag);
```

