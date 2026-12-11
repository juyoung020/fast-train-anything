# 고정점 반복을 원시연산으로 등록, 역방향은 adjoint 고정점 반복(전개 저장 없음) (`implicit-fixed-point-vjp`)

- 분류: `differentiation`
- 병목: `activation-memory`, `iteration-count`
- 사용 저장소: 1개

## 사례

### [HIPS/autograd](../../analyses/HIPS__autograd.md)

- 근거: [autograd/misc/fixed_points.py · fixed_point / fixed_point_vjp](https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/autograd/misc/fixed_points.py)
- 학습에 쓰는 법: 안쪽 반복 풀이(평형·트림·DEQ)를 미분할 때 반복 전개를 테이프에 저장하지 않고 해에서 adjoint 를 푼다.
- 함정: 역방향 고정점도 수렴해야 함(같은 tol 사용)

```
def fixed_point_vjp(ans, f, a, x0, distance, tol):
    def rev_iter(params):
        a, x_star, x_star_bar = params
        vjp_x, _ = make_vjp(f(a))(x_star)
        return lambda g: vs.add(vjp_x(g), x_star_bar)
```

