# 매핑된 호스트 플래그를 도는 1스레드 블로킹 커널로 스트림을 막고 측정 대상 런치를 쌓은 뒤 해제 (`blocking-kernel-launch-queue`)

- 분류: `measurement`
- 병목: `launch-overhead`, `measurement-error`
- 사용 저장소: 1개

## 사례

### [NVIDIA/nvbench](../../analyses/NVIDIA__nvbench.md)

- 근거: [nvbench/blocking_kernel.cu · block_stream, blocking_kernel::block](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/blocking_kernel.cu), [nvbench/detail/measure_cold_launch_timer_core.cuh · unblock_stream_noexcept](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold_launch_timer_core.cuh)
- 학습에 쓰는 법: 짧은(수 us) 커널 시간을 잴 때 CPU 런치 지연이 섞이지 않게 런치를 미리 큐에 쌓는다
- 함정: 측정 대상이 장치 동기화를 하면 교착 → exec_tag::sync 지정, 타임아웃으로 강제 해제 후 경고
- 함정: 외부 프로파일러 사용 시 --profile로 블로킹 커널 끔

```
while (!(*flag) && (!use_timeout || now < timeout_point)) { now = device_clock::now(); }
...
cudaHostRegister(&m_host_flag, sizeof(m_host_flag), cudaHostRegisterMapped);
block_stream<<<1, 1, 0, stream>>>(m_device_flag, m_device_timeout_flag, timeout);
```

