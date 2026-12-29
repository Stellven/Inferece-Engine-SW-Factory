# Verification

Run `PYTHONPATH=. python -m pytest -o addopts='' -q tests/factory/test_actor_route.py` with the Factory runtime dependencies installed. Use the same tests on a clean M2 copy and the candidate in a loopback-only network.

| Check | Method |
| --- | --- |
| UX-355/V01 | Drive the native Controller and SDK against independently authenticated loopback listeners. Check the request count, credential match, pinned model, 401 handling and other role calls. |
| UX-355/V02 | Submit normal and fresh campaign requests with a missing file. Recheck after removing a previously valid key and exercise malformed settings before model dispatch. |
