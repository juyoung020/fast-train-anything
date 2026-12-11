# 통신 연결을 장치 핸들로 커널에 넘겨 put/signal/wait 을 커널 안에서 호출(계산·통신 한 커널) (`device-side-channel-primitives`)

- 분류: `kernel-fusion`
- 병목: `communication`, `host-sync`, `launch-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [microsoft/mscclpp](../../analyses/microsoft__mscclpp.md)

- 근거: [include/mscclpp/memory_channel_device.hpp · MemoryChannelDeviceHandle](https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/include/mscclpp/memory_channel_device.hpp), [include/mscclpp/port_channel_device.hpp · PortChannelDeviceHandle::put / signal / wait](https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/include/mscclpp/port_channel_device.hpp), [README.md · On-GPU Communication Interfaces Channels](https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/README.md)
- 학습에 쓰는 법: 다중 GPU 시뮬·학습에서 계산 커널 끝에 이웃 GPU 로 직접 put 해 커널 경계·호스트 동기화를 없앤다
- 함정: PortChannel 은 호스트 프록시(FIFO) 경유, MemoryChannel 은 NVLink/xGMI 직접 load/store — 경로별 지연이 다름

```
__global__ void gpuKernel() {
  // Only one thread is needed for this method.
  channel.put(/*dstOffset=*/ 0, /*srcOffset=*/ 0, /*size=*/ 1024);
}
__device__ void barrier() { channel.signal(); channel.flush(); channel.wait(); }
```

