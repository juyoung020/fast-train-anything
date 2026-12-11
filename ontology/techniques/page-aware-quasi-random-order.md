# 데이터 파일 페이지 몇 개만 버퍼에 두고 그 안에서 무작위 추출하는 준무작위 순서(무작위 접근 I/O 제거) (`page-aware-quasi-random-order`)

- 분류: `data-pipeline`
- 병목: `dataloader-stall`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [libffcv/ffcv](../../analyses/libffcv__ffcv.md)

- 근거: [ffcv/traversal_order/quasi_random.py · generate_order_inner](https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/traversal_order/quasi_random.py)
- 학습에 쓰는 법: 디스크보다 큰 리플레이·오프라인 RL 데이터셋은 덩어리 단위로 읽고 덩어리 안에서 섞는다
- 함정: 분산 모드 미구현(NotImplementedError), 버퍼는 2*batch_size 페이지
- 함정: 완전 무작위보다 상관이 남음 — 메모리 부족할 때의 절충

```
for page_ix in range(num_pages): random.shuffle(page_to_samples_array[page_ix, :page_size])
page_order = np.random.permutation(num_pages)
while next_page < num_pages and len(current_pages) < buffer_size:
    current_pages.append(page_order[next_page]); next_page += 1
selected_page_ix = np.random.randint(0, len(current_pages))
```

