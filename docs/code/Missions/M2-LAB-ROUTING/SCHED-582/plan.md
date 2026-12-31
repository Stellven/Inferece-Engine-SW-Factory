# Implementation and verification

Trace Controller delivery through `execute_direct_node`, `try_direct_source_deliver`, source sealing, `draft_task`, mailbox publication and the receipt manifest. A native source build uses one contract slot at a time. Cycle through slots in order and keep the existing bundle cache. Check an explicit stock pin against the base tree before submitting any work. A separate IFBench plan retains its own grouping.

Exercise both direct and matrix deliveries. Read back each sealed package through the native source selector. Repeat the two failing cases with the stricter #607 Manager. Include build reuse, no-op rejection, partial publication and replay. Run the registered Factory checks.
