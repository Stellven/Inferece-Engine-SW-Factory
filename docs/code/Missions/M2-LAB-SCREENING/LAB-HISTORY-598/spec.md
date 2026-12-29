# Acceptance

- **AC-1** Intersect exact campaign, wave, task, target profile and target ID on the visible request index and on runs before applying a positive limit. Preserve unfiltered responses and permissions. Reject ambiguous selectors. Exclude rows without matching evidence. No remote per-request lookup may be needed to establish scope.
- **AC-2** Rebuild measurement scope from the sealed package. Preserve scope after restart, filter queue receipts and keep pending jobs and lease ownership accurate. Limit the history returned without truncating scheduler state.
- **AC-3** With Bluezone and Spark present, switching scope changes the visible rows, receipt history and detail calls. Verify a separate unfiltered control. Track native Cockpit forwarding as an integration dependency.
