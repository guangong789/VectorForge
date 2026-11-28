# C++ query batch consumer

`QueryBatch` owns request vectors and predicates and retains one
`shared_ptr<const ValidatedDataset>`. The ownership group must keep the
pointed-to snapshot alive. Keep the batch and snapshot alive and stationary
during execution, and any aliases to moved-in request data read-only. Each
request uses the public synchronous trusted executor. Results own their values.

## Execution contract

- An omitted worker budget executes directly on the caller. A positive budget
  `B` starts `min(B, request_count)` workers on a completed nonempty batch.
  The budget applies to each invocation. Empty batches start zero workers.
  Moved-from batches fail before budget validation. A moved-from dataset yields
  a per-query error when used.
- Contiguous ranges are the default (S0). Round-robin (S1) uses a cyclic stride.
  Dynamic (S2) claims one request at a time with a relaxed CAS. Concurrent
  executions have independent claim state and result storage. Each slot has one
  writer, and the workers join before the caller reads the results.
- Each input index receives an owning result or an `exception_ptr`. A failed
  query does not stop other requests. Thread-start and FP setup failures
  propagate after joining started workers. Caller FP restoration failure also
  propagates and discards internal outcomes.
- Requests start in `FE_DFL_ENV` with nearest rounding, clear FP flags and zero
  `errno`. On x86-64 the consumer checks masked exceptions and FTZ/DAZ off.
  The coordinator restores its caller's FP environment and `errno`; outcomes
  contain query results or exceptions. The synchronous core has its own
  Contract S covering caller FP state and mathematical-provider effects.

## Reproduction

Use the [consumer build and benchmark commands](../../../README.md#build-test-and-run).
The workload verifies every result against an independent full-sort oracle. The
`--export FILE` exactness gate writes to a fresh path. Workload modes and options
are listed when the executable is invoked without arguments.

`--mixed` uses a three-predicate filter for half the requests and matches every
row for the other half. `--order` accepts `light-first` (default), `heavy-first`,
`alternating` and `shuffled`. It permutes the same request identities.
`--requests 32` extends the default eight-query stream. The runner measures
thread startup, execution and join within batch time. Admission, request
preparation, verification and output are outside that interval. `serial_a`
and `serial_b` are equivalent serial modes used to observe timing variation.
Activity counts show overlapping query scopes. The raw JSONL retains settings,
identity fingerprints, per-request intervals and separate worker diagnostics.

Run the summary parser tests with:

```sh
python3 -B examples/integration/ai_retrieval/test_summarize_query_batch.py
```

For the concurrency suite, use a separate GCC or Clang ThreadSanitizer build:

```sh
cmake -S examples/integration/ai_retrieval -B build-tsan -DCMAKE_BUILD_TYPE=Debug \
  -DVECTORFORGE_SOURCE_DIR="$PWD" -DVECTORFORGE_BUILD_AI_RETRIEVAL_WORKLOAD=ON \
  -DCMAKE_CXX_FLAGS='-fsanitize=thread -fno-omit-frame-pointer' \
  -DCMAKE_EXE_LINKER_FLAGS=-fsanitize=thread
cmake --build build-tsan --target vectorforge_ai_retrieval_batch_tests -j 4
TSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-tsan -R '^ai_retrieval_query_batch$' --output-on-failure
```
