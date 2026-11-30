# Review instructions: compiler invocation and kernel cache

Perspectives: `shared-state`, `performance`.

## What Important means here

- A cache key that misses an input that changes the compiled output, for example a compiler flag or the platform.
- A disk cache fill path that does not hold the same cross-process lock as its sibling path.
- A compiler subprocess call that interpolates input into a shell string.
- An artifact path that ignores `TORCH_NEURONX_DEBUG_DIR` or `TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS`.

## Always check

Read `docs/AI-compilation-kernels.md` before you apply these checks.

- Document each new environment variable in `docs/environment_variables.md`.
- Document each compiler CLI flag in the compiler documentation that owns the flag.
- Use no hard-coded artifact paths.
