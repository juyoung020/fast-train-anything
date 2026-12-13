# Apply only links the physics engine reports as changed to the ECM (full comparison otherwise) (`changed-only-sync`)

- Category: `data-pipeline`
- Bottleneck: `algorithmic-complexity`, `memory-bandwidth`
- Repositories: 1

Also known as: Apply only links reported as changed by the physics engine to the ECM (full comparison otherwise)

## Cases

### [gazebosim/gz-sim](../../analyses/gazebosim__gz-sim.md)

- Evidence: [src/systems/physics/Physics.cc · PhysicsPrivate::ChangedLinks (ChangedWorldPoses)](https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/systems/physics/Physics.cc), [src/systems/physics/Physics.cc · linkWorldPoses — skipping pose updates if a link's pose didn't change](https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/systems/physics/Physics.cc)
- Use in training: Sync sim→observation buffers only for changed entities (dirty set) — wins in scenes with many static objects
- Pitfalls: If the engine does not support ChangedWorldPoses, falls back to iterating all links

