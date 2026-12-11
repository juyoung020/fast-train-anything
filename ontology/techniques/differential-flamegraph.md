# 전후 두 접힌 스택을 합쳐 증감을 색으로 보이는 차분 플레임 그래프(총 샘플 정규화) (`differential-flamegraph`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [brendangregg/FlameGraph](../../analyses/brendangregg__FlameGraph.md)

- 근거: [difffolded.pl · normalize (-n)](https://github.com/brendangregg/FlameGraph/blob/41fee1f99f9276008b7cd112fca19dc3ea84ac32/difffolded.pl)
- 학습에 쓰는 법: 최적화 전후 학습 스텝 프로파일 비교로 어떤 함수가 줄었는지/새로 생겼는지 확인
- 함정: 사라진 스택은 한쪽 폭 기준 그림에서 안 보이므로 양방향(--negate) 둘 다 그려야 함
- 함정: 샘플 수가 다르면 -n 정규화 필요

```
# USAGE: ./difffolded.pl [-hns] folded1 folded2 | ./flamegraph.pl > diff2.svg
# diff1.svg: widths show the before profile, colored by what WILL happen
# diff2.svg: widths show the after profile, colored by what DID happen
```

