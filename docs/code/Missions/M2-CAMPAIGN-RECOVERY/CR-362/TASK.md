# CR-362 · Resume one protected checkpoint

[Register](../TASKS.md) · Revision 1 · 2026-12-21 · Executor Codex

[Issue #362](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/362) covers the next settled operator pause after [CR-357](../CR-357/TASK.md). Keep the existing campaign, admitted task, dispatch and remaining budget. Do not infer a transport incident, issue a new Start, recreate missing records or operate on the reported campaign.

## CR-362-IF-001 · Revision 1

The Cockpit reuses the authenticated same-origin JSON route `POST /api/factory/cockpit/campaign-recovery`. Send `action=preview_follow_up` and `campaign_id`, then `action=resume_follow_up` and the complete preview as `confirmation`. The server supplies the pause, prior receipt and release, dispatch, final and evidence digests. The browser cannot assert a correction. A conflict returns HTTP 409 and requires a fresh review. The response confirms a native release. Progress remains on the original campaign.

[Acceptance](spec.md) · [Plan](plan.md) · [Evidence](tasks.md)
