# Freeze the interaction list after a given iteration instead of rebuilding every iteration (`interaction-list-freeze`)

- Category: `kernel-structure`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Freeze the interaction list after a given iteration instead of rebuilding it every iteration

## Cases

### [OpenVSP/OpenVSP](../../analyses/OpenVSP__OpenVSP.md)

- Evidence: [src/vsp_aero/Solver/VSP_Solver.C · FreezeMultiPoleAtIteration_ (CreateSurfaceVorticesInteractionList only when CurrentWakeIteration_ <= FreezeMultiPoleAtIteration_)](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/VSP_Solver.C)
- Use in training: Rebuild slowly changing structures such as neighbor lists and collision candidates only every few steps.

