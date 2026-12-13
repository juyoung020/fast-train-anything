# Compute cost and Jacobian with Warp GPU kernels inside a CasADi Callback wired to a CPU NLP solver (IPOPT) (`gpu-kernel-in-solver-callback`)

- Category: `sim-porting`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Compute cost and Jacobian with Warp GPU kernels inside a CasADi Callback and connect to a CPU NLP solver (IPOPT)

## Cases

### [leggedrobotics/foci](../../analyses/leggedrobotics__foci.md)

- Evidence: [src/environment/convolution.py · BaseConvolutionFunctor](https://github.com/leggedrobotics/foci/blob/0e38d7e253fd93650307457ca50270d76b497340/src/environment/convolution.py)
- Use in training: Incremental porting - move only one expensive term (collision, contact) to GPU and keep the rest of the existing CPU optimizer structure.
- Pitfalls: Host<->device round trip per callback — only favorable with few decision variables (estimate)

