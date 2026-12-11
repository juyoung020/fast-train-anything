# 파일 구간 중 페이지 정렬된 가운데만 O_DIRECT 로 읽고 앞뒤 비정렬 부분은 버퍼드 I/O, 버퍼 비정렬이면 정렬 바운스 버퍼 경유 (`opportunistic-direct-io`)

- 분류: `data-pipeline`
- 병목: `cache-miss`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [rapidsai/kvikio](../../analyses/rapidsai__kvikio.md)

- 근거: [cpp/include/kvikio/detail/posix_io.hpp · posix_host_io (Direct pread with bounce)](https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/detail/posix_io.hpp)
- 학습에 쓰는 법: 한 번만 읽는 대용량 데이터는 페이지 캐시를 오염시키지 않게 Direct I/O

```
// Buffer not page-aligned: use bounce buffer for Direct I/O
auto bounce_buffer = BounceBufferPoolType::instance().get();
auto* aligned_buf  = bounce_buffer.get();
```

