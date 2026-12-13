# Skip systems/variables unreachable from the current derivative seed (design var -> response) in linear solves via graph reachability; cache results (`relevance-pruning`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Decide by graph reachability which systems and variables are unrelated to the current derivative seeds (design variables -> responses), skip them in linear solves, and cache the result

## Cases

### [OpenMDAO/OpenMDAO](../../analyses/OpenMDAO__OpenMDAO.md)

- Evidence: [openmdao/utils/relevance.py · get_relevance (relevance_cache key=(id(model), wrt, of)), Relevance.active / set_seeds](https://github.com/OpenMDAO/OpenMDAO/blob/3cd7292f29081a26a671665c567658deaf98a5ed/openmdao/utils/relevance.py)
- Use in training: In multi-loss, multi-output models, skip sub-computations that do not contribute to a given output's gradient via graph analysis.
- Pitfalls: Can be turned off with the OPENMDAO_NO_RELEVANCE environment variable (for debugging).

