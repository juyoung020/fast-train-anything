# Hot loops (UVLM, beam solver) in C++/Fortran shared libraries, Python only assembles via ctypes (`native-kernel-ctypes-offload`)

- Category: `cpu-parallel`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Hot loops (UVLM, beam solver) are C++/Fortran shared libraries; Python only assembles via ctypes

## Cases

### [ImperialCollegeLondon/sharpy](../../analyses/ImperialCollegeLondon__sharpy.md)

- Evidence: [sharpy/aero/utils/uvlmlib.py · UvlmLib = ct_utils.import_ctypes_lib(..., 'libuvlm'); VMopts.NumCores](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/aero/utils/uvlmlib.py), [.gitmodules · lib/UVLM, lib/xbeam submodules](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/.gitmodules)
- Use in training: In a Python training env, move only the aero/structural step into a native library and pass a core-count option to cut step cost.
- Pitfalls: mismatched ctypes struct definitions vs C++ structs give silently wrong values — pin versions

```
UvlmLib = ct_utils.import_ctypes_lib(SharpyDir + '/lib/UVLM/lib', 'libuvlm')
self.NumCores = ct.c_uint(options['num_cores'])
```

