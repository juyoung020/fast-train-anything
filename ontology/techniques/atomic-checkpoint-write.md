# 체크포인트를 임시 파일에 쓰고 os.replace 로 교체, 최근 N 개만 유지 (`atomic-checkpoint-write`)

- 분류: `postprocessing-reduction`
- 병목: `correctness-risk`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [kyegomez/OpenMythos](../../analyses/kyegomez__OpenMythos.md)

- 근거: [training/3b_fine_web_edu.py · save_checkpoint](https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/training/3b_fine_web_edu.py)
- 학습에 쓰는 법: 긴 학습이 저장 중 죽어도 직전 체크포인트가 깨지지 않게.

```
tmp_path = final_path + ".tmp"
...
os.replace(tmp_path, final_path)
```

