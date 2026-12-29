# Verification evidence

2026-12-21 · M2 `016430dd9` · Linux · Python 3.12.16 · openJiuwen 0.1.18 · OpenAI SDK 3.62.2

| Work | Acceptance and check | Result |
| --- | --- | --- |
| Native route and compatibility | AC-001, AC-003 · V01 | All five cases passed. The private and sealed Actor cases each produced one authenticated request. A wrong key produced one private rejection. Shared Actor, Scheduler, Planner, Reviewer and CC Factory calls reached their expected listeners. |
| Admission and worker checks | AC-002 · V02 | All fourteen cases passed, including loss of the key after admission. Invalid settings stopped before dispatch. |
| Queued worker startup | AC-002 · V02 follow-up | On top of `efa1ba6ab`, both new tests reached the process launcher after a key was removed. With the fix, both the built-in and configured command reject the missing key before spawning. |

The follow-up ran on isolated Linux, Python 3.12, using `pytest -o addopts="" -q tests/factory/test_actor_route.py tests/factory/test_bluezone_fast_screen.py -k "not native_actor_uses_one_route and not private_route_does_not_capture"`. All 137 selected cases passed. The five real SDK routing cases from the earlier run require OpenJiuwen and were excluded from this container.

The same 19 tests on clean M2 produced 17 failures and two passing compatibility controls. The tests used isolated temporary state and loopback endpoints without live model or GPU work. The historical deployment revisions named in #355 were unavailable.

An additional 89-test regression set had 88 passes and the same failure on both revisions. `test_actor_iterations_import_handles_invalid_configuration[invalid-40]` expects 40 while M2 commit `7c6712678` set the fallback to 64. The separate Actor budget guard passed on the candidate.

## December 29 · M2 6057bf2a3

UX-355-AC-001 through AC-003. The new pool bridge used to overwrite the private Actor endpoint while retaining its key. Both a frozen model snapshot and a live pool selection reproduced the mismatch. The bridge now leaves the explicit Actor pair intact. The worker still rechecks the final environment at spawn.

Linux Python 3.12, network isolated, tree 921ae2efd701. All 23 tests passed with python -m pytest -o addopts="" -q tests/factory/test_actor_route.py using the local openJiuwen package, MCP and synthetic loopback listeners. This covers the four native Controller variants and the other callers. The broader selection passed 206 cases, excluding those five SDK cases run separately. The earlier Windows SDK trial did not complete because the Controller uses POSIX user IDs. No running campaign or live provider was used.
