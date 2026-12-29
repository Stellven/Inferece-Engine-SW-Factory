# LAB-HISTORY-598 · Scoped Lab history

PennXue owns the Lab Manager portion of [#598](https://github.com/Stellven/Inferece-Engine-SW-Factory/issues/598) on [#606](https://github.com/Stellven/Inferece-Engine-SW-Factory/pull/606). Preserve the [Factory custody contract](../../../../architecture/factory/INTEGRATION.md) and the scheduler's live view of resources.

## SCREENING-IF-008@r1

The Manager filters authorized request IDs and runs before the client reads details. Measurements and delivery receipts use the same scope because Cockpit displays both alongside those requests. The [Lab API](../../../../../deploy/lab_agent/README.md#measurement-index-shared-vocabulary-and-n-spark-deployment) defines selectors and limits.

The Cockpit owner, @chocobo9, selects the active campaign, forwards the query to all four reads and bounds the remaining detail probes. The All view omits the selectors. Authentication and live capacity remain independent of history filters. Cockpit process control, deployment provenance, wave state and changes to the Factory store remain with that owner.

[Acceptance](spec.md) · [Plan](plan.md) · [Verification](tasks.md)
