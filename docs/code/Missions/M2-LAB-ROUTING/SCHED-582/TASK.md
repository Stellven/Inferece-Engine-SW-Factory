# SCHED-582 · Native source delivery

PennXue proposes this Scheduler change for the owner of [#582](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/582) and [#600](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/600). The two failing Scheduler controls in [#607](https://github.com/Stellven/Inferece-Engine-SW-Factory/pull/607) exercise the native single-candidate rule in [#597](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/597) (LAB-IF-597 r1).

Direct source requests keep their legacy task, node and run bindings. This change does not synthesize wave identifiers or modify compiled comparisons, the Lab admission rules or the separate GUI dispatcher.

[Acceptance](spec.md) · [Plan](plan.md) · [Checks](tasks.md)
