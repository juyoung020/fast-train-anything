# Keep a set of static models and sub-links excluded from updates (`static-entity-skip`)

- Category: `divergence`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Maintain sets of static models and child links to exclude from updates

## Cases

### [gazebosim/gz-sim](../../analyses/gazebosim__gz-sim.md)

- Evidence: [src/systems/physics/Physics.cc · staticEntities (std::unordered_set<Entity>)](https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/systems/physics/Physics.cc)
- Use in training: Remove non-moving obstacles and terrain from the step update path

