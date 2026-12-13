# Whole-device-code link-time optimization with -dlto + nvJitLink (`device-lto-link`)

- Category: `jit-compilation`
- Bottleneck: `instruction-throughput`, `register-pressure`
- Repositories: 1

Also known as: Link-time optimization of all device code with -dlto + nvJitLink

## Cases

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- Evidence: [src/mw/cuda_exec.cpp · compileCode (OptMode::LTO, NVJITLINK_INPUT_LTOIR)](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/cuda_exec.cpp)
- Use in training: So device functions split across several translation units are inlined inside the megakernel
- Pitfalls: Link time increases, and in debug mode only -G turns optimization off

```
if (opt_mode == CompileConfig::OptMode::LTO) {
  compile_flags.push_back("-dlto");
  linker_flags.push_back("-lto");
}
```

