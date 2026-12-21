# UX-355 · Native Actor route

[Register](../TASKS.md) · Revision 1 · 2026-12-21 · Executor Codex

[Issue #355](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/355) covers Cockpit admission, the native worker and its model request. Verify with offline endpoints on M2. Leave existing campaigns running.

## UX-355-IF-001

The host supplies `FACTORY_ACTOR_OPENAI_BASE_URL` and `FACTORY_ACTOR_API_KEY_FILE` together. Only the native Controller's Actor turn uses this pair. The [Controller settings](../../../../architecture/factory/CONTROLLER.md) define the normal shared and Reviewer routes. The browser payload and its pinned model are unchanged.

[Acceptance](spec.md) · [Verification](plan.md) · [Evidence](tasks.md)
