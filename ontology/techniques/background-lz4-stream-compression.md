# 수집 스레드가 고정 프레임 단위로 LZ4 스트림 압축해 전송(호출 스레드와 분리) (`background-lz4-stream-compression`)

- 분류: `postprocessing-reduction`
- 병목: `network-bandwidth`, `postprocessing-cost`, `serialization`
- 사용 저장소: 1개

## 사례

### [wolfpld/tracy](../../analyses/wolfpld__tracy.md)

- 근거: [public/client/TracyProfiler.cpp · Profiler::CommitData (LZ4_compress_fast_continue, TargetFrameSize)](https://github.com/wolfpld/tracy/blob/74af82a55a5a51318b57f5bc7cf32716311029c7/public/client/TracyProfiler.cpp)
- 학습에 쓰는 법: 학습 로그·롤아웃 스트리밍을 별도 스레드에서 LZ4 압축해 PCIe·네트워크·디스크 부담을 줄인다
- 함정: 3배 크기 링 버퍼로 이전 프레임을 사전(dictionary)으로 재사용

```
if( m_bufferOffset > TargetFrameSize * 2 ) m_bufferOffset = 0;
const lz4sz_t lz4sz = LZ4_compress_fast_continue( (LZ4_stream_t*)m_stream, data, m_lz4Buf + sizeof( lz4sz_t ), (int)len, LZ4Size, 1 );
```

