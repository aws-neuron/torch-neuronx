# Review instructions: C++ extension

Perspectives: `shared-state`, `performance`.

## What Important means here

- A race, a deadlock, a use-after-free, or a wait that can hang. This includes a future with no producer on a failure or shutdown path.
- A cache key that misses an input that changes the output, or a key that can collide across modes, ranks, or runs.
- A raw pointer or handle into a cache entry that can outlive an eviction.
- A lock held across a call into Python, or a callback called while a lock is held.
- An added host sync, an added device-to-host or host-to-device transfer, or a lock on a per-op or per-allocation path that the description does not state.

## Always check

- A new asynchronous path honors `NEURON_LAUNCH_BLOCKING`.
- A CPU bounce is marked as a fallback through the op-tracking helper, not as an executed op.
- A transient compile error is not stored for the life of the process.

Read `docs/AI-csrc.md` before you apply the checks below.

- Keep Python and C++ registration consistent when both paths apply.
- Release dispatcher locks before any call into Python.
- Use RAII guards for runtime handles, allocators, profiler scopes, and locks.
- Hold the GIL while code accesses a `PyObject*`. Release the GIL for long C++ work that does not access Python objects.
- Do not keep a borrowed Python reference across a GIL release.
- Replace a Python container slot before the old value can run finalization code.
- Preserve a documented public binding name and signature, or give a migration path. The private `_C` extension and its Python callers ship in the same wheel. Search the public docs, examples, and external callers before you call a `_C` change a compatibility break.

### Persistent NEFF cache
- Read `docs/AI-compilation-kernels.md` for a change under `core/compilation/`.
- Keep the content-addressed key from the serialized HLO or MLIR bytes plus the compiler configuration.
- Require an extra identity input only for output-changing behavior that the serialized IR or the compiler configuration does not encode.
- Prove that artifacts made under old semantics become cache misses.
- Serialize compilation for one cache key, so that concurrent callers cannot race.
