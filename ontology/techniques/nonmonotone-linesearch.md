# 이동평균 기준 비단조 Armijo 선탐색 + 필터 선탐색 (`nonmonotone-linesearch`)

- 분류: `gradient-based`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Simple-Robotics/aligator](../../analyses/Simple-Robotics__aligator.md)

- 근거: [include/aligator/core/linesearch-nonmonotone.hpp · NonmonotoneLinesearch](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/core/linesearch-nonmonotone.hpp), [include/aligator/core/filter.txx · FilterTpl::run](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/core/filter.txx)
- 학습에 쓰는 법: 잡음 있는 목적에서 엄격한 단조 감소를 요구하지 않아 스텝이 덜 잘려 수렴이 빨라진다

```
mov_avg = avg_eta * avg_weight * mov_avg + phi0;
avg_weight = avg_eta * avg_weight + 1;  mov_avg /= avg_weight;
phia <= mov_avg + options_.armijo_c1 * a_opt * dphi0;
```

