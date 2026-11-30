# Shared State and Lifecycle Review Perspective

Question: can the change corrupt, leak, hang, or reuse state that more than one thread, stream, process, or rank can see?
Compare the change against the lock, ownership, shutdown, and fork paths, and against every input that changes a cached result.
This perspective is path-triggered. Run it for `torch_neuronx/csrc/`, `torch_neuronx/distributed/`, and `torch_neuronx/streams.py`.
Also run it when the diff touches locks, threads, futures, caches, cache keys, shutdown, fork, or ownership.

## How to review

1. Read `docs/AI-csrc.md` and `docs/AI-compilation-kernels.md` first. They state the GIL, cache, and lock contracts.
2. List each shared object that the diff adds or changes: a global, a static, a registry, a cache, a queue, or a counter.
3. For each shared object, write down the threads that read it and write it. Name the lock or atomic that guards each access.
4. For each new or moved lock, write the lock order. Search the callees for a second lock, a callback, or a call into Python.
5. For each future, promise, condition variable, or counter, find the producer. Check every early return and every shutdown path.
6. For each cache, list every input that changes the cached output. Compare that list with the key fields.
7. For each pointer or handle into a container, find the code that can erase the entry. Check the order of the two events.
8. Search the diff for `fork`, `register_at_fork`, `pthread_atfork`, `is_in_bad_fork`, and `static`. Read the child path.
9. Read the tests. Check that a test restores each global it changes.
10. Use read-only commands only: `git grep`, `git log -p`, and `git show`. Do not run a build to prove a race.

## Defect classes

### Incomplete or colliding cache key
- Rule: a cache key includes every input that changes the cached output. The key excludes per-call values and object addresses.
- Why: a missing input lets one configuration load the result of another configuration. The result is wrong output or a wrong NEFF.
- Detect: find each new option, mode, or flag in the diff. Search every key builder for that option.
  Key builders include `torch_neuronx/csrc/core/cache/CompilationCacheKey.cpp`, `torch_neuronx/csrc/core/cache/CacheKeyGenerator.cpp`,
  `torch_neuronx/python_ops/compilation/hlo_cache.py`, `torch_neuronx/python_ops/torch_mlir/kernel.py`, and `torch_neuronx/neuron_dynamo_backend/compile.py`.
  Check that persistent keys carry the platform target, the logical core count, and the compiler options (`BuildCompilerExtension`).
  Check that a removed key token (for example a device index or a rank) has no rank-dependent lowering or collective behind it.
  Look for a default `repr` or `id` in a key. Look for a key that parses printed graph text with no dynamic-shape data.
  Check each construction site of a key class. A flag that only some call sites pass gives two identities for one artifact.
  For CI or test caches, check that the prefix carries the target, the shard, and the execution mode, including a mode set only by environment.
- Accepted fix: add the option to the key in one shared helper that every call site uses. Use a stable name in place of a default `repr`.
  Put a mode tag in a key format that existing key parsers still accept.
  Example: before, `key = f"{op}|{shape}"`. After, `key = f"{op}|{mode}|{shape}"`, built in one helper.
- Not a defect when: the cached program depends only on the fields in the key. Ask the author to name the input that differs.
  Not a defect when the option cannot change in one run and the cache lives for one run only.
- Label: Important when a reachable input changes the output and is not in the key. Question when the effect is not clear.

### Per-run or per-rank state in a shared or serialized cache
- Rule: an object that a persistent cache or a cross-rank cache stores holds no per-run, per-rank, or per-process value.
- Why: a warm-cache load reuses the producer run's directory, rank, or policy. Ranks can also overwrite each other's entries.
- Detect: find objects that `torch_neuronx/neuron_dynamo_backend/cache_artifact.py` or a pickled artifact stores. Look for a rank, a path, or a pid.
  When the diff narrows a per-rank cache directory, check that the shared part holds nothing rank-specific.
  When a per-process directory comes from an environment variable, check that the value is unique per rank.
- Accepted fix: store only compile-time values. Compute the rank and the runtime policy again at load time.
  Document the uniqueness requirement when the code cannot check it.
- Not a defect when: the shared cache is keyed by a graph and configuration hash that is the same on all ranks.
- Label: Important.

### Disk cache miss path without the cross-process lock
- Rule: every path that fills a shared disk cache entry runs under the same `FileLock` as the sibling path.
- Why: with no lock, N processes lower or compile the same key at the same time. This wastes time and can race on the write.
- Detect: compare the new miss path with the eager path in `torch_neuronx/python_ops/torch_mlir/kernel.py` and the path in `torch_neuronx/neuron_dynamo_backend/backend.py`.
  Check the fallback branch after a declined read. A fallback outside the lock regenerates the entry in every process.
  Keep the order: check, lock, check again, compile, atomic write. See `docs/AI-compilation-kernels.md`.
- Accepted fix: move the miss path and each fallback regeneration under the lock.
- Label: Important.

### Work with no producer, or a blocked worker
- Rule: each future, promise, callback, or wait counter has a producer on every path, including failure and shutdown.
- Why: a waiter with no producer hangs. A pool worker that blocks on a future also blocks every other key in the pool.
- Detect: in `torch_neuronx/csrc/core/compilation/CompilationCache.cpp`, follow each `PendingCompilation` entry to its completion.
  Check what `Submit` in `torch_neuronx/csrc/core/compilation/CompilationThreadPool.h` does after shutdown starts. A silent drop leaves an entry with no owner.
  Look for `future.get()` or `wait()` with no timeout inside a pool task.
  Check every early return on a failure path. It must still increment a group counter or signal the waiter.
  In `torch_neuronx/csrc/core/OperationExecutionEngine.cpp`, check that a failed constituent op still lets the group become ready or fail.
- Accepted fix: register a callback on the pending entry and return. The owner takes the callbacks under the lock and calls them after unlock.
  Make a rejected submit report failure. Then remove the pending entry and deliver exactly one failure callback.
  Make the failure path update the same counter as the success path.
- Not a defect when: a single shared host worker blocks by design, and no queued work behind it is a prerequisite for the peer that unblocks it.
- Label: Important when a reachable path can hang. Question for a design trade-off on a shared worker.

### Distributed rendezvous and delivery order
- Rule: a rank waits only on peers that will make progress. A reader waits for the delivery event of the write it reads.
- Why: a global barrier hangs when some ranks never take part. A blocking store `get` in a batch can deadlock across batches.
  A read gated only on a sequence field can see partial data.
- Detect: in `torch_neuronx/csrc/core/rdma/RdmaManager.cc`, find each blocking store `get`, `set`, and barrier on a lazy path.
  Check a batch that mixes sends and receives. Ask whether a receive can wait on a send that this rank posts later.
  Check that a completion event is recorded and consumed, not only logged.
  Do not accept `volatile` or byte order inside one remote write as a memory-order guarantee.
  For ring slots, check whether more same-key transfers than slots can be in flight in one batch.
  For test workers, check that each worker gets a distinct port when the optional port setting is not set.
- Accepted fix: use peer-local rendezvous in place of a global barrier. Use one non-blocking progress loop that retries a missing key.
  Gate each read on the matching completion. Size the ring from the per-batch count of transfers per peer and tag.
- Not a defect when: a later pass renumbers duplicate channel IDs across the module. Check for that pass before you report.
- Label: Important.

### Lock order, lock scope, and callbacks under a lock
- Rule: hold each mutex in its own scope unless the code needs both. Do not call a callback or a sync while you hold a lock.
- Why: a callback that frees a tensor can enter the allocator again and take the same mutex. Two locks in opposite orders deadlock.
  A device sync inside a C++ cache release can deadlock with a Python-side sync.
- Detect: in `torch_neuronx/csrc/core/allocator/`, find calls into `ShelvesCleanupRegistry` or other registered callbacks under a pool mutex.
  When a resolver or callback takes a second lock, write the acquisition order. Check for any thread that takes them in the other order.
  Look for a new synchronize call in a cache-release path that Python can call, for example near `emptyNrtBufferCache`.
- Accepted fix: collect the data under the first lock, release it, and then resolve or call back.
  Split nested scans into one scope for each mutex, with one fixed order where a transfer needs both.
- Not a defect when: the locks are taken one after the other and the second lock is a leaf. Ask for the lock matrix first.
- Label: Important when a reachable deadlock exists. Question when the order is safe but not documented.

### Raw pointer or handle that outlives its owner
- Rule: a pointer or handle into a container stays valid until the last user releases it.
- Why: eviction or a clear can free the entry while a kernel still points into it. The result is a crash or a read of freed memory.
- Detect: in `torch_neuronx/csrc/core/compilation/CompilationCache.h`, `NeffBytesPtr` points into a cache entry, and `active_cache_keys_` is a set, not a count.
  Check each insert site for an eviction call (`CheckAndEvictIfNeeded`) before the entry is marked active (`MarkEntryActive`).
  Check that a callback that can drop the last owner does not run before a later use of the same state. Look for a keep-alive copy.
  Look for a registry keyed by `id()` with no strong reference. A collected object lets a new object reuse the id.
  For slices of a parent buffer, check that the parent cannot be freed first.
- Accepted fix: hold a `shared_ptr` or a reference count at the ownership root. Hold a keep-alive copy on every path.
  Store the objects, not their ids. When the author defers the root fix, ask for a TODO at the exact site.
  Example: before, `const Entry* p = &cache[k];`. After, `std::shared_ptr<Entry> p = cache[k];`.
- Label: Important for a reachable use-after-free. Nit for an ownership invariant that has no current failure.

### Destruction order and teardown
- Rule: a global registry has a defined destruction order. A destructor releases each resource that a cleanup routine releases.
- Why: static objects destroyed in an unknown order give undefined behavior at exit. A skipped cleanup leaks device memory.
- Detect: look for a new function-local static or global singleton in `torch_neuronx/csrc/`.
  Compare it with `torch_neuronx/csrc/core/utils/NeuronResourceManager.h`.
  Check that a destructor clears retired or parked resources in the correct order with their owners.
- Accepted fix: move the registry into the central resource manager. Call the cleanup routine from the destructor.
- Label: Important for static destruction undefined behavior. Nit for a missing clear in a destructor.

### GIL rules at the C++ and Python boundary
- Rule: release the GIL before a join on a thread that can need the GIL. Do not take the GIL on a runtime worker thread.
- Why: a join with the GIL held deadlocks when the joined thread waits for the GIL. `TORCH_CHECK` can take the GIL to build a backtrace.
- Detect: find joins in `torch_neuronx/csrc/distributed/NeuronWatchdog.cpp` and other `stop()` paths. Check for `gil_scoped_release` behind a held-GIL check.
  On a runtime worker or allocator path, look for `TORCH_CHECK`. Use the macros in `torch_neuronx/csrc/core/utils/NeuronExceptions.h`.
  For a static that holds a Python object, ask whether code can touch it after interpreter finalization.
- Accepted fix: restore the GIL release before the join when the GIL is held. Replace `TORCH_CHECK` with `EXECUTION_RUNTIME_CHECK` or a plain exception.
- Not a defect when: the function runs only on a cache miss with the GIL held. It cannot run after finalization.
- Label: Important for a deadlock. Nit for `TORCH_CHECK` on a path that is not hot and not on a worker.

### Initialization order and process-wide configuration
- Rule: lazy init that a thread pool can reach is thread-safe. An initialized flag is set only after every init step succeeds.
- Why: a race in lazy init creates two objects or reads a partial object. An early flag reports ready after a failed step.
  A static that caches an enable flag at first use freezes that value for the process.
- Detect: find lazy per-device state, for example streams in `torch_neuronx/csrc/c10/neuron/NeuronStream.cpp`. Check for `std::call_once`.
  Find each assignment to an `initialized_` flag. Check that no failing step comes after it.
  Find a field set on one thread and read on a worker. Check that it is atomic or fenced like other init state.
  Find a function-local static whose value comes from an enable check. Ask if the setting can change later.
  For init-time environment configuration, check that the code parses it once and all readers see one value.
- Accepted fix: use a per-device `std::call_once`. Set the flag at the end of init. Check enablement at sample time.
  Parse init-time configuration once into a function-local `static const`.
- Not a defect when: a lock guards lazy first use only, for example compile-only mode with virtual devices.
- Label: Important for a race or a frozen flag that makes a feature fail. Nit for a configuration value that is not latched.

### Fork safety
- Rule: an atfork child handler takes no lock. A fork handler clears runtime state only for a bad fork.
- Why: the child inherits a mutex in the locked state and deadlocks. A handler that always clears a callback stops a feature in a safe child.
  A forked child that submits into an inherited engine hangs, because its worker threads did not survive the fork.
- Detect: search for `pthread_atfork` in `torch_neuronx/csrc/core/NeuronBindings.cpp` and `register_at_fork` in `torch_neuronx/__init__.py`.
  Read `torch_neuronx/csrc/core/NeuronDevice.cpp` for the bad-fork flag. Check that the handler does only atomic stores.
  Check that a removed `is_in_bad_fork` check does not let a child reach an engine with dead threads.
  Check the Python "installed" state. A child that keeps it set does not install the callback again.
- Accepted fix: make the flag atomic and remove the mutex. Clear the observer only in a bad fork, or register it again in a safe child.
  Explain the child behavior in a comment at the handler.
- Not a defect when: a separate init lock covers concurrent callers and spawn needs no extra code.
- Label: Important for a hang or a silent feature stop. Question when the fork policy is an owner decision.

### Inconsistent or unneeded synchronization
- Rule: use one mechanism for one invariant. Every path that updates the shared value uses the same mechanism.
- Why: a lock on increments only, with atomic decrements, gives inconsistent snapshots. A mutex on a hot path adds contention.
- Detect: find a mutex and an atomic that guard the same field. Find a new lock in a path that was lock-free before.
  Check stream code in `torch_neuronx/csrc/core/streams/StreamImpl.cpp` and counters in `torch_neuronx/csrc/core/metrics/NeuronMetrics.h`.
  For new work under a hot stream mutex, estimate the hold time.
- Accepted fix: use a compare-and-swap loop. Use its result to pick the single thread that does follow-up work.
  Keep a lock only where a shared pointer can change at the same time.
  Example: before, `lock(m); peak = max(peak, cur);`. After, a CAS loop that returns `true` only for the thread that set the peak.
- Not a defect when: the author shows a concrete thread path that needs the lock. Ask for the race before you ask for a lock.
- Label: Important for inconsistent results or a measured hot-path cost. Nit for a redundant atomic. Question for defensive locking.

### Check-then-act race on a shared entry
- Rule: a re-check of shared state must not discard a valid result. Removal of shared hooks must not break an in-flight call.
- Why: a stale failed entry from another thread can make a good disk result fail. Hook removal can break thread-local state in another thread.
- Detect: in `torch_neuronx/csrc/core/compilation/CompilationCache.cpp`, follow a persistent hit that meets a failed in-memory entry.
  In `torch_neuronx/module_auto_compile.py`, check promotion against other threads that hold invocation state.
  When a missing notify is safe by an invariant, check that a comment states the invariant.
- Accepted fix: let a valid result replace a failed entry that no kernel references. Add deterministic tests for the overlap.
  Add a comment that names the invariant and the future paths that must notify.
- Not a defect when: one thread is the only consumer and holds the lock across find and splice.
  Not a defect when a success and a failure cannot both occur for one key.
- Label: Important for a reachable wrong failure. Nit for a missing invariant comment.

### Unbounded growth and retained objects
- Rule: a global list, map, or registry that grows on each call has a bound or a release path.
- Why: a long-running process leaks memory. A registry that holds live tensors blocks storage reuse.
- Detect: find `append`, `push_back`, or store keys with a sequence number in a global. Find closures that capture tensors in a registry.
  Check `torch_neuronx/python_ops/torch_mlir/` and `torch_neuronx/csrc/core/rdma/RdmaManager.cc` for per-message keys.
- Accepted fix: use a bounded `deque(maxlen=...)`. Release the entry on the success path. Plan reuse of per-message store keys.
- Not a defect when: the number of keys is bounded in practice, for example one entry per mapped memory region or per peer and tag.
- Label: Important for growth on each call. Question for growth bounded by workload.

### Global state that leaks between tests
- Rule: a test or a conftest restores each process-wide setting that it changes.
- Why: with `pytest --forked`, teardown runs in the child. A patch installed at collection time stays in the parent for later tests.
- Detect: find environment changes and patches at import or collection time in a `conftest.py`. Find tests that set global runtime modes.
  Check sibling suites that import the same conftest.
- Accepted fix: scope install and teardown to a fixture. Remove an override that other suites inherit.
- Label: Important when another test can see the change.

## False-positive traps

- Ask for a concrete thread path before you ask for a lock. Many PyTorch scripts are single-threaded, and a one-time static assignment needs no lock.
- A pool or worker that is single-threaded by design is not a defect. Report it only when queued work is a prerequisite for the blocker.
- A cache key that omits a value is correct when the cached output does not depend on that value. Ask the author to name the input that differs.
- A race that needs a success and a failure for the same key is not reachable when a key fixes the compile input.
- A test that the author ran and that passed is evidence against a proposed race. One NEFF runs on a core at a time.
- An ordering bypass inside one device and one hardware FIFO queue keeps order. Check the device and queue conditions first.
- A problem that exists on the base branch is Pre-existing. Ask for a TODO at the exact site when the author defers it.
- A fork policy, for example whether to allow fork for parallel tracing, is an owner decision. Label it Question.

## Checklist

- Protect shared mutable caches and registries. Add a lock for lazy registration outside import-time GIL serialization.
- Use one lock order across the dispatcher, cache, and compilation paths.
- Avoid a check-then-write race around cache entries. Serialize compilation for each cache key.
- Protect shared C++ state with a mutex or a correctly ordered atomic. Use `std::lock_guard` or `std::unique_lock` for lock lifetime.
- Hold the GIL for Python object access. Do not use a borrowed Python reference after a GIL release.
- Replace a container slot before you decrement the old reference.
- Make a custom autograd backward safe across worker threads.
- Use Neuron events and stream guards for cross-stream synchronization.
