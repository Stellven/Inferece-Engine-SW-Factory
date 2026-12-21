# CR-357 · Recover a paused Fresh Bluezone campaign

[Register](../TASKS.md) · Revision 1 · 2026-12-21 · Executor Codex

[Issue #357](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/357) requires one explicit recovery of the same task. The original Start, attempt and pause must remain attributable to the campaign. Do not contact live workers or release the reported campaign for verification.

## CR-357-IF-001

An authenticated operator posts a preview with `campaign_id` to `/api/factory/cockpit/campaign-recovery`. Confirming posts the complete preview as `confirmation` with action `resume` to the same route. HTTP 409 requires refreshing the state. A release receipt confirms the native release only. Later progress belongs to the original campaign.

[Acceptance](spec.md) · [Plan](plan.md) · [Evidence](tasks.md)
