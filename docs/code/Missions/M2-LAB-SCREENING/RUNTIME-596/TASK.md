# RUNTIME-596 · Validate runtime settings and select the Lab GPU target

PennXue owns the Lab changes for [#596](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/596). Phase 1 covers source checks, pre-build validation and launch settings. Phase 2 covers local Bluezone and remote Spark inventory, native builds, measurement and screening. Phase 3 covers inherited GPU leases, concurrent Manager state, Lab process cleanup and diagnostic errors.

## SCREENING-IF-004@r1

Node checks and the isolated Lab use `bluezone_screen.validate_runtime_file(blob_bytes, mode=...)` for the root `factory-bluezone-runtime.json`. It returns a validated object or raises `ValueError`. A missing file leaves defaults intact. A present empty object is an explicit configuration. The [source bundle](../../../../architecture/factory/LAB-MANAGER.md) and [screening receipt](../SCREENING-431/TASK.md) formats stay unchanged.

## SCREENING-IF-005@r1

The Lab caller supplies the target profile. Bluezone needs two distinct GPUs for paired evidence. Spark needs one GPU with both a stock and a candidate measurement. Existing Bluezone callers retain their two-device contract. Fresh and release qualification stay pinned to Bluezone.

| Profile | Dispatcher | Native build | Measurement |
| --- | --- | --- | --- |
| `bluezone-sm89` | Local Granite and LFM2.5 | x86_64, SM 89 | Stock and candidate on both devices |
| `spark-gb10` | Remote MiMo | aarch64 or arm64, SM 121 | Stock and candidate on one device |

Resolve the admitted profile with `targets.lab_profile`. Pass the same `target_profile` to Lab builds, measurements, result checks and cache lookups. The isolated build command accepts `build <bundle> <cache> <cuda> [mode [shared_ccache jobs]] --target-profile <profile>`. The default for existing callers is `bluezone-sm89`. A missing device never selects a different target.

Keep the local Bluezone dispatch and remote Spark mailbox separate. #597 owns the source package, Lab builder and Bluezone dispatch. #582 and #598 must land before changing GUI executor admission and publication.

## SCREENING-IF-006@r1

Accept the Agent's existing single inherited descriptor or a comma-separated list of `GPU-uuid=fd` pairs in `FACTORY_LAB_BLUEZONE_LEASE_FD`. Each descriptor must reference the provisioned device lock. Keep the lease until teardown and host checks finish. Coordinate the POSIX group runner with [#597](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/597), which owns `lab_build.py` and the Agent.

[Acceptance](spec.md) · [Implementation and checks](plan.md) · [Results](tasks.md)
