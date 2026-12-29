# Acceptance

- AC-1. Each selected native candidate gets its own request, in manifest order, with that slot's checks, source and launch settings. Reuse each bundle across runtime variants.
- AC-2. Keep the stock reference in the contract. Reject a mismatched explicit baseline, filter unchanged stock, and keep a runtime-only treatment. Native admission still rejects a packed multi-candidate payload.
- AC-3. Preserve the delivery budget, distinct request keys and complete receipt manifest. A retry after three of eight deliveries must complete exactly the missing five.
