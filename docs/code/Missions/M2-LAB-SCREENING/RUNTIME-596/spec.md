# Acceptance for phase 1

1. AC-001. Fresh and managed launches share the five fields `switches`, `env`, `launch`, `speculation` and `activation_markers`. Reject unknown or duplicate fields, unsafe variables, debug and opt-out switches, and contradictory settings. Source environment values must be strings. The existing seed entry point converts finite numbers and booleans to strings before validation.
2. AC-002. Check the captured Bluezone custody diff and the final Git tree from the Lab bundle. Only a regular non-executable file up to 4096 bytes can supply settings. Invalid input must identify the problem and never call `assemble`. Valid sources retain the same settings after a build cache hit.
3. AC-003. On the isolated staging GUI, submit a bad and a valid Granite candidate together. The bad file must fail in under a second with no CUDA compilation. Its sibling must complete. This live threshold comes from #596.

## Acceptance for phase 2

1. AC-004. Advertise Granite and LFM2.5 on Bluezone and MiMo on Spark. Admit the medium Bluezone and large Spark jobs. Build the corresponding native architecture and CUDA SM, with independent cache entries for the same source.
2. AC-005. Require same-device stock and candidate results for every GPU in the selected profile through screening and both formal tiers. Reject missing, repeated and mismatched devices. Choose an ephemeral loopback port inside each isolated server run.
3. AC-006. Bound both CMake steps. A timeout propagates and leaves no staged or published binary for the failed build.

## Acceptance for phase 3

1. AC-007. Acquire one or two verified UUID locks, preserve inherited leases during contention, and reject duplicate, substituted or unrelated descriptors. Release a partial acquisition before retrying.
2. AC-008. Concurrent saves leave a complete, durable JSON snapshot. A failed write preserves the previous file and removes its temporary file. A slow notification lookup cannot block a run update.
3. AC-009. Stop the isolated server group on normal exit, startup failure or measurement error. Bound waits, avoid signalling a reaped leader, and check device usage before releasing the lease.
4. AC-010. A corrupt report and failed background operations produce safe, contextual warnings. Retain useful error details for retrying collections without disclosing credentials.
