# Review instructions: distributed Python layer

Perspectives: `shared-state`.

## What Important means here

- A rank that waits on a peer that does not make progress, or a receive posted in an order that can deadlock across batches.
- A tag or slot that two in-flight operations can share.
- A reader that does not wait for the delivery event of the write that it reads.
- A process-wide setting that a test changes and does not restore.

## Always check

Read `docs/AI-distributed.md` before you apply these checks.

- A new collective extends the C++ `NeuronBackend`, `NeuronWork`, and `NeuronWatchdog` path.
- A new collective is reachable through DeviceMesh and DTensor when that applies. Its DTensor tests are under `tests/distributed/dtensor/`.
- An all-reduce change composes with bucketing and the premultiplied-sum behavior.
- A multi-device test uses the established marker of the repository.
- Stream and event order stays explicit.
