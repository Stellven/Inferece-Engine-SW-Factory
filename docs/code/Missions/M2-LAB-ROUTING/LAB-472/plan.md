# LAB-472 · Verification

[Task](TASK.md) · [Acceptance](spec.md) · [Evidence](tasks.md)

Install on Linux with the [guide](../../../../INSTALL_GUIDE.md).
For the local smoke test, use a disposable state directory with
`--cpu-only --studio-url http://factory.example:19210`, run `--check` and
compare the launch line with `--print-connect-cmd`. Install the desktop
from the same checkout and confirm that it starts in thin mode.

Run the [Factory workflow](../../../../../.github/workflows/factory-ci.yml)
and the following checks with the same Python dependencies and built SPA.

```bash
PYTHONPATH=. python -m pytest -o addopts='' -q \
  tests/factory/test_{cockpit_launch_unblock,installers_and_lab_bootstrap,windows_desktop_compat}.py \
  tests/factory/test_{cockpit_tailnet_server,cockpit_device_queue}.py
PYTHONPATH=. BLUEZONE_LIVE_E2E=0 python -m pytest -o addopts='' -q \
  tests/factory/test_cockpit_ux_e2e.py::test_issue_472_desktop_factory_errors \
  tests/factory/test_deterministic_agent_replay_e2e.py \
  tests/factory/test_unattended_frontend_e2e_gate.py
```

For AC4, confirm the deployed revisions and idle GPUs, then use the printed
desktop command with a trusted Factory URL. Submit a four-candidate Granite
wave from Cockpit. Check campaign history, paired GPU execution and lease
release. Verify the report digest against the campaign. Use an isolated
desktop session with an invalid credential for the failure check.
