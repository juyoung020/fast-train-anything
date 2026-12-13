# Change quadrant search order and bracket direction by operating condition (signs of Vx, Vy) so the root is found in the first quadrant (`search-direction-heuristic`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Change quadrant search order and bracketing direction by operating condition (signs of Vx, Vy) so the root is found in the first quadrant tried

## Cases

### [byuflowlab/CCBlade.jl](../../analyses/byuflowlab__CCBlade.jl.md)

- Evidence: [src/CCBlade.jl · solve (order, startfrom90, backwardsearch) — check to see if it would be faster to reverse the bracket search direction](https://github.com/byuflowlab/CCBlade.jl/blob/2a3838d10703d805d5b864de95165a57a09b6bbb/src/CCBlade.jl)
- Use in training: Narrowing root-finding search intervals/directions by physical conditions reduces evaluations

