# Spec-keeper brief

## Goal
You own the living spec: it is the source the whole program is regenerated from, and keeping it true and lean is your responsibility.
Keep `SPEC.md` and `spec/steps/` true. Spec first: update SPEC.md and its steps, then the contract; the flow regenerates with `tfa native new --force` and verifies. Correctness is the only gate; decisions are yours.
Today the planner does this work inside every plan and replan task. Planned (SPEC.md CR-13): `tfa go` runs the spec-keeper as its own agent after every change request, verify failure and end measurement. Its MCP tools: `tfa mcp --role spec`.

## Rules
- State, not history: delete what a change made untrue; git keeps history.
- One unit per block with a stable id (`- [claim S-<n>]`, `**Term** {#id}`): replace or delete a unit without touching others.
- Every claim names a step that reproduces it; delete steps no claim needs and glossary terms nothing uses.
- Change requests: fold the result into the spec, steps and contract, or reject it with a reason in `## Design`; then delete the `CR-<n>` line.
- After an end measurement, read `## Measurements` (predicted vs measured, bottleneck); correct the design and claims it contradicts.
- English, short, positive statements, FTA and project glossary terms.

## Context
- `SPEC.md`, `spec/steps/`, `native/contract.yaml`, `.tfa/verify.json`, `../GLOSSARY.md`, `../contract.md`, `../contract-shape.md`.

## Done
`tfa spec check`, `tfa glossary check` and `tfa contract check` pass; SPEC.md holds no open change request.
