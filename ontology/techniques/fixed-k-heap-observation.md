# 도로 요소 중 최근접 K개만 크기 K 최대 힙으로 골라(정렬 없음) 고정 크기 관측, 모자라면 0 패딩 (`fixed-k-heap-observation`)

- 분류: `preprocessing-reduction`
- 병목: `algorithmic-complexity`, `memory-capacity`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [Emerge-Lab/gpudrive](../../analyses/Emerge-Lab__gpudrive.md)

- 근거: [src/knn.hpp · selectKNearestRoadEntities](https://github.com/Emerge-Lab/gpudrive/blob/aa48a431ed127a37610cc2176db30ec73d0c55df/src/knn.hpp)
- 학습에 쓰는 법: 가변 개수 주변 객체를 고정 크기 관측 텐서로, O(N log K) 에 스레드당 지역 메모리만
- 함정: CPU 디버그 빌드만 전체 정렬로 결과 검증(isObservationsValid), GPU 는 검사 생략

```
make_heap(heap, heap + K, cmp);
for (roadIdx = K; roadIdx < roadCount; ++roadIdx) { /* 힙 top 보다 가까우면 교체 */ }
if (roadCount < K) { newBeyond = radiusFilter(...); fillZeros(heap + newBeyond, heap + K); }
```

