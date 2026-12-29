# Runtime validation and native target selection

- B01 uses the screening launch rules for seed and file inputs. Validate the raw seed against its evidence before converting scalar values. Keep ngram argument generation independent of the entry point to avoid recursion.
- B02 applies the captured patch to a private Git index with the pinned base objects. Lab verifies the resulting tree against the bundle, reads the bounded blob and checks SCREENING-IF-004@r1 before calling the compiler. Only Lab builds the source.
- B03 resolves SCREENING-IF-005@r1 from the registered target, uses its CPU and CUDA settings for compilation, and partitions the CDR cache by target. Keep the existing Bluezone resident path and image labels stable. Limit CDR configuration to 300 seconds and compilation to 1800 seconds by default.
- B04 compares stock and candidate on each admitted GPU. Use a private loopback endpoint for each measurement and keep the diagnostic launch digest independent of the port.
- B05 validates inherited descriptors against UUID lock files and keeps the handoff intact on contention. Use a private session per server and observe exit before reaping the group leader. Check GPU state on the host because the measurement sandbox has its own PID namespace.
- B06 serializes state snapshots and atomically replaces the durable JSON file. Read notification status after releasing the Manager lock. Redact exception text before retaining or reporting it.

## Checks

- V01 covers AC-001 and AC-002 on Linux from the repository root. Run `python -m pytest -o addopts="" -q tests/factory/test_bluezone_runtime_prebuild.py tests/factory/test_node_check.py::test_bluezone_custody_checks_the_captured_runtime_diff_before_verification`. Use real Git bundles, a call counter for invalid candidates and a CMake C executable for build and cache reuse.
- V02 covers AC-003 after staging. Use the real browser on `:19216`, record the wave ID, the bad key, rejection latency, compiler invocations and the valid sibling’s receipt. Keep the shared M2 service unchanged.
- V03 covers AC-004 through AC-006. Exercise the local queue, a fixture Spark mailbox, native build commands, timeout cleanup, screening, ranking and isolated server arguments. Follow up with live LFM2.5 admission on staging and a GB10 run when the integrated callers are available.
- V04 covers AC-007 through AC-010 with inherited POSIX descriptors, concurrent readers and writers, a blocked notification query, real subprocess groups, simulated GPU telemetry and damaged artifacts.
