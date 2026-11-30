# Review instructions: torch.compile backend

Perspectives: `performance`.

## What Important means here

- A graph pass or decomposition that changes the result for an input that eager mode handles correctly.
- A new graph break, recompilation, or serialized compile on a common path that the description does not state.
- A global side effect that changes `torch.compile` behavior for other backends.
- A new failure that does not use the lowering error type, so the eager-fallback setting no longer applies.

## Always check

Read `docs/AI-dynamo-backend.md` before you apply these checks.

- The change keeps the documented mode, shape, dtype, and input-layout contract.
- A new graph transform is under the established FX pass directory, is local and composable, and follows the `NeuronFXPass` and `PassResult` convention.
- A pass mutates `gm.graph` in place when the surrounding passes do. It calls `gm.graph.lint()` and `gm.recompile()` after the mutation.
- `PassResult.modified` states whether the pass changed the graph.
- A decomposition-table addition is guarded by the intended operation.
- An `@nki_op` boundary stays without an unintended graph break.
- An explicit identity input is required only for compile-time behavior that the serialized IR and the compiler configuration do not encode.
- A change to attention, sharding, or precompile runs the related test suite.
