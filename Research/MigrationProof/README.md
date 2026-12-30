# Serial migration check and attention hold

On 30 December UTC the M5 Pro completed the [development checkout](https://github.com/matthewfusco-martechia/OS_Inference/commit/7dd0c04cc97c213ccfb15bad32a231784b010adc) pilot on AC power. We used one serial build, one physical queue, and Qwen3-14B with 4-bit weights. We checked the build against 20 Release objects and independently compiled the six native objects. The [empty-archive protocol](https://github.com/matthewfusco-martechia/OS_Inference/tree/7dd0c04cc97c213ccfb15bad32a231784b010adc/Research/ProjectFallbackAudit) requires the same predictions and active cache as the earlier 8K control.

| Request | Processed / reused | IDs matching | Active rows | Sampled peak | Exit poll misses |
|---|---:|---:|---:|---:|---:|
| Fresh | 8,192 / 0 | 64/64 | 8,255 | 9.494 GiB | 1 |
| Empty archive | 8,192 / 0 | 64/64 | 8,255 | 9.008 GiB | 0 |

Both processes exited cleanly with the same active cache digest. The 64-ID stream includes predictions after the first stop. The cache covers the input and 63 feedback IDs. The empty directory forced recomputation from zero. We observed no swaps in either process. One final observation was missed after the fresh process exited. Samples cannot bound instantaneous memory use.

**Decision.** Continue research in the verified checkout. Keep the previous sources available for rollback. This checks fallback after an unavailable archive. It does not test MLX runtime failover, natural response latency, general quality or release readiness.

## Separate 8K attention attempt

The [short attention screen](../ShortAttentionGate/README.md) built successfully. After the attempt began, the system swap counters changed during the prelaunch check. The supervisor stopped with exit 1. It launched no child and recorded no numerical or timing output. The counter change does not identify a cause. Retain the spent attempt. Keep dependent reader experiments disabled until a separately registered screen passes. Preserve the standard engine and fallback.

## Offline verification

Run `python3 -I -B -S Research/MigrationProof/test_summary.py` from this branch. It hashes the 64 public reference IDs as compact decimal JSON without a newline and checks both digests, routes, active cache and allocation sizes, the sampling record and the refusal. The [summary](summary.json) omits local paths, raw process records and clocks. The checks establish consistency with the [public reference](../../Review/docs/prefill/project-cycle/evidence/v9-8192/8192-controls/results.jsonl). Independent physical reproduction requires the same engine, hardware and checkpoint.
