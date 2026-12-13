# GPU sim model variant: primitive colliders instead of meshes, convex hull vertex cap (maxhullvert=32), elliptic → pyramidal cones, reduced impratio and condim (`gpu-friendly-model-variant`)

- Category: `contact-collision`
- Bottleneck: `algorithmic-complexity`, `branch-divergence`, `memory-capacity`
- Repositories: 1

Also known as: Model variants for GPU sim; primitive collision instead of meshes, convex hull vertex cap (maxhullvert=32), elliptic to pyramidal cone, reduced impratio/condim

## Cases

### [google-deepmind/mujoco_menagerie](../../analyses/google-deepmind__mujoco_menagerie.md)

- Evidence: [aloha/mjx_aloha.patch · aloha.xml → mjx_aloha.xml](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/aloha/mjx_aloha.patch), [README.md · <model>_mjx.xml / scene_mjx.xml](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/README.md)
- Use in training: Robot models for GPU batched RL swap collisions to primitives/low-vertex convex hulls and reduce condim and cone type to lower per-world contact cost.
- Pitfalls: gains, friction and contact dims change (kp 2000→365, condim 6→3) so dynamics differ from the original; revalidate policy sim2real against the variant
- Pitfalls: inferred: default cone becomes pyramidal, removing MJWarp's elliptic-cone branch

```
-  <option cone="elliptic" impratio="10"/>
+  <option impratio="5"/>
+    <mesh maxhullvert="32"/>
-        <geom group="3" type="mesh" condim="6" friction="1 5e-3 5e-4" solref=".01 1"/>
+        <geom group="4" type="mesh" contype="0" conaffinity="0"/>   (mesh collision off)
+    <geom class="primitive_collision" type="capsule" fromto="..." size="0.03"/>
```

