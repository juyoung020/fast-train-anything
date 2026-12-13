# vrcp14pd approximate reciprocal + one FMA Newton-Raphson step: division only as precise as needed (`reciprocal-newton-raphson`)

- Category: `precision`
- Bottleneck: `instruction-throughput`, `latency-bound`
- Repositories: 1

Also known as: vrcp14pd approximate reciprocal + one FMA Newton-Raphson step to divide with only the needed precision

## Cases

### [intel/optimization-manual](../../analyses/intel__optimization-manual.md)

- Evidence: [https://www.intel.com/content/www/us/en/developer/articles/technical/intel64-and-ia32-architectures-optimization.html · Optimization Reference Manual — division/reciprocal approximation chapter (example code = this repo)](https://www.intel.com/content/www/us/en/developer/articles/technical/intel64-and-ia32-architectures-optimization.html), [chap18/ex33/double_div_14.s · double_div_14 (14-bit, no NR)](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap18/ex33/double_div_14.s), [chap18/ex33/double_div_26.s · double_div_26 (1 NR step)](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap18/ex33/double_div_26.s)
- Use in training: In sim hot loops heavy on division/normalization, buy only the precision the error tolerance allows to gain throughput
- Pitfalls: Separate 14/26/52/53-bit variants — if 53-bit (IEEE exact) is needed vdivpd may be better
- Pitfalls: Result bits differ from vdivpd → conflicts with bitwise determinism checks

```
vrcp14pd zmm2, zmm1          ; approx 1/b (14-bit)
vmulpd   zmm3, zmm0, zmm2    ; q0 = a * r
vmovapd  zmm4, zmm0
vfnmadd231pd zmm4, zmm3, zmm1 ; e = a - q0*b
vfmadd231pd  zmm3, zmm4, zmm2 ; q1 = q0 + e*r
```

