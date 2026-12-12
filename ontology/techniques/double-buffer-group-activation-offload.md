# 층 그룹 단위 활성 CPU 오프로드 — d2h·h2d 전용 스트림 두 개 (`double-buffer-group-activation-offload`)

- 분류: `gpu-residency`
- 병목: `activation-memory`, `gpu-idle`, `pcie-transfer`
- 사용 저장소: 1개

다른 이름: 층 그룹 단위 활성 CPU 오프로드 — d2h·h2d 전용 스트림 두 개, 그룹 커밋 시점에 한 그룹 늦게 일괄 오프로드·역전파에서 한 그룹 앞서 일괄 프리페치, 같은 저장소 텐서는 한 번만 복사

## 사례

### [modelscope/ms-swift](../../analyses/modelscope__ms-swift.md)

- 근거: [swift/callbacks/activation_cpu_offload.py · AsyncDoubleBufferGroupOffloadHandler.bulk_offload_group / synchronize_on_group_commit_forward / bulk_reload_group](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/callbacks/activation_cpu_offload.py)
- 학습에 쓰는 법: 활성 메모리가 병목인 긴 시퀀스 학습에서 재계산 없이 메모리를 줄이고 복사는 계산 뒤에 숨긴다
- 함정: 층 계산 시간 > 그 층 활성의 PCIe 전송 시간일 때만 완전히 숨겨짐(짧은 시퀀스면 오히려 느림)
- 함정: 이중 버퍼라 동기 버전보다 GPU 메모리를 한 그룹분 더 씀
- 함정: FSDP 파라미터는 필터로 제외(파라미터까지 내리면 재수집과 충돌), _get_unique_tensor_key 로 뷰 중복 복사 방지
- 함정: NPU 는 pinned 비동기 복사를 못 믿어 동기 복사로 내려감

```
self.d2h_stream = get_torch_device().Stream()
self.h2d_stream = get_torch_device().Stream()
...
if self.layer_window_map[self.offloaded_group_count] == current_group:
    self.d2h_stream.wait_stream(get_torch_device().current_stream())
    get_torch_device().current_stream().wait_stream(self.d2h_stream)
    ...
    if self.offloaded_group_count < (self.num_offload_group - 1):
        self.bulk_offload_group(self.offloaded_group_count + 1)
```

