# Acceptance

| ID | Observable result |
| --- | --- |
| UX-355/AC-001 | A native Actor request uses the configured endpoint, matching key and pinned model. An authentication failure stays on that endpoint. |
| UX-355/AC-002 | Invalid configuration blocks managed admission and native dispatch. A worker detects a key that disappeared after admission. |
| UX-355/AC-003 | With no override the Actor uses the shared route. Scheduler, Planner, Reviewer and CC Factory keep their own routing when the override is present. |
