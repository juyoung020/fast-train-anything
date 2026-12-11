# 마지막 축 바이트가 16의 배수·주소 16B 정렬·stride 정렬일 때만 float4 로 전역↔타일 복사(런타임 검사, aligned=True면 컴파일 검사) (`vectorized-128bit-tile-copy`)

- 분류: `memory-layout`
- 병목: `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- 근거: [warp/native/tile.h · tile_vectorized_check_t::tile_can_vectorize](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/native/tile.h)
- 학습에 쓰는 법: 관측·상태 배열의 마지막 축을 16바이트 배수로 패딩해 벡터 로드 경로를 타게
- 함정: vec3 last_dim=3 은 36B 라 마지막 float4 가 넘쳐 읽음 → 거부(주석 예)
- 함정: 비정렬 128비트 로드는 정의되지 않은 동작

```
static constexpr bool size_aligned = last_dim_bytes % (int)sizeof(float4) == 0;
ok = ok && (reinterpret_cast<uint64_t>(global128) % sizeof(float4) == 0);
ok = ok && (global.data.strides[d] % sizeof(float4) == 0);
```

