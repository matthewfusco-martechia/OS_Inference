# Restore phase and sampling checks

Run `python3 -I -B -S Research/ProjectRestoreWitness/test_witness.py -v` from the research root. The tests authenticate [the capped parent](../../docs/prefill/project-cycle2/evidence/rc-32704-01/index.json) and read its public records 05, 06 and 09. They add **synthetic** sampling intervals for testing. The parent did not record these intervals.

## Child replay

Pin [witness.py](witness.py) in the child runner and call `witness(rec, i)` before stripping additional fields. Use the original service index, even when an action repeats. The function leaves its argument unchanged, returns `True` on success and raises `ValueError` on rejection. It accepts 32,704-token actions 05 save, 06 stock and 09 fit-edited. Apply it at collection and replay.

Keep the child-specific tile or chunk checks, the full [parent verifier](../ProjectRestoreCapCheck/study.py) and the comparison to each sealed parent's response fingerprint. Those establish the registered route, outputs, state, usage, storage, acquisition order and process guards. This additional check needs a full child receipt. A failed attempt remains in the child supervisor's failure record.

## Clock and memory interpretation

* Record one `sweep_ns` pair per successful process sample, enclosing the original observation call. Both endpoints are positive monotonic nanoseconds since spawn. The rounded sample timestamp has a one-microsecond tolerance. A confirmed final exit miss after phase 13 has no successful interval. Keep all tied maximum samples. Only an entire sweep within a phase can localize that observation.
* Turn times are relative to host entry. Add the entry offset before checking that the foreground offer and completion marks lie inside A, before A's first delivery. The save path has one seed turn. The 09 replacement is refused after B and retains both agents and the ticket.
* MLX active deltas use the initialized reader as the baseline. During the nested call the four 32K parent jobs all show an additional 131,072 bytes above the mapping and paused tail. This exceeds four bytes per prompt ID by 256 bytes. Its owner is unknown. Both cleanup marks retain eight bytes in all published parent jobs. The checks require these observed values.
* A released MLX view does not release the public KV reservation. Cache bytes can exceed the selected 192 MiB cache limit. Process samples, MLX high water, RSS high water and the KV ledger measure different quantities. No phase check establishes physical erasure, peak attribution to one kernel or a latency gain.
