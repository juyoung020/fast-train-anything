# CUDA 텐서의 bool()·isinf 검사값들을 추적 시작 시 한 번의 D2H 복사로 모아 두고 검사는 사본을 읽음 (`batched-host-scalar-reads`)

- 분류: `launch-sync`
- 병목: `host-sync`
- 사용 저장소: 1개

## 사례

### [optiland/optiland](../../analyses/optiland__optiland.md)

- 근거: [optiland/_host_values.py · host / absorbs / _copy](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/_host_values.py), [optiland/surfaces/surface_group.py · _host_value_scope](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/surfaces/surface_group.py), [tests/test_host_values.py · test_a_cuda_trace_does_not_wait_in_the_batched_checks](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/tests/test_host_values.py)
- 학습에 쓰는 법: GPU 학습 루프의 분기용 스칼라 읽기(.item, bool)를 스텝 시작 한 번으로 묶어 동기화 횟수를 1로
- 함정: 스코프 안에서 해당 텐서를 제자리 변경하면 사본이 낡음(금지 규칙)
- 함정: requires_grad 값은 호스트 읽기 없이 항상 적용 경로

```
# On a CUDA device, each such check copies the value to the host, and the copy waits until
# the device has done all queued work. The scope copies the values of these checks to the host
# in one device-to-host copy, and the checks read the copies.
```

