# Descend a grid agglomeration hierarchy, computing far-enough loops at one coarse level (AGMP) (`agglomerated-multipole-interaction`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Descend the agglomeration hierarchy and compute influence from one coarse level for loops that are far enough away (AGMP)

## Cases

### [OpenVSP/OpenVSP](../../analyses/OpenVSP__OpenVSP.md)

- Evidence: [src/vsp_aero/Solver/VSP_Solver.C · VSP_SOLVER::CreateSurfaceVorticesInteractionList](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/VSP_Solver.C), [src/vsp_aero/Solver/VSP_Agglom.C · VSP_AGGLOM](https://github.com/OpenVSP/OpenVSP/blob/db456f703b28991c9fe269a393a297ef12c030aa/src/vsp_aero/Solver/VSP_Agglom.C)
- Use in training: Simulations with N-body, particle or vortex interactions cut O(N^2) to near O(N log N) with hierarchical agglomeration lists.
- Pitfalls: Default FarAway_=5, 4x and x-distance scaling for supersonic (Mach>1) - the far-field criterion sets accuracy
- Pitfalls: If the wake moves the list must be regenerated -> freeze after a set number of iterations with FreezeMultiPoleAtIteration

```
Test = FarAway_ * ( Loop.Length() + Loop.CentroidOffSet() );
if ( Level == MGLevel_ || ( Test <= Distance && !inside_box(Loop.BoundBox(), xyz) ) ) {
   // Add this level's loop edges to the interaction list
} else { // if too close, push the finer-level child loops onto the stack
```

