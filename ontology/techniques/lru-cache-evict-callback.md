# 용량 고정 LRU 캐시, 축출 시 콜백으로 GPU 자원 해제 (`lru-cache-evict-callback`)

- 분류: `memory-layout`
- 병목: `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Xarin94/Corv-GCS](../../analyses/Xarin94__Corv-GCS.md)

- 근거: [libs/core/LruCache.h · LruCache (capacity 1500 위성 텍스처)](https://github.com/Xarin94/Corv-GCS/blob/4532a304e8480df1e09f2ce5622dcad52f285a61/libs/core/LruCache.h)
- 학습에 쓰는 법: 지형·텍스처·데이터셋 조각을 GPU에 올릴 때 용량 고정 캐시와 축출 콜백으로 VRAM 상한을 지킨다

