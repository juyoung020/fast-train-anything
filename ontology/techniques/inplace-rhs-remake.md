# In-place f(du,u,p) form + remake to minimize allocation when rebuilding problems (`inplace-rhs-remake`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`, `python-overhead`
- Repositories: 1

Also known as: In-place f(du,u,p) form + remake to minimize allocation when regenerating the problem

## Cases

### [SciML/ModelingToolkitCourse](../../analyses/SciML__ModelingToolkitCourse.md)

- Evidence: [docs/src/lectures/lecture1.md · in-place form / remake](https://github.com/SciML/ModelingToolkitCourse/blob/caf41b7ca6ed2c5a3ee2c97be511d690709adc9e/docs/src/lectures/lecture1.md)
- Use in training: Do not create a new problem every episode - reuse it by changing only initial values and parameters.

