# What fits when a project changes

The original research comparison allowed 6 GiB of key-value cache so that three independent histories could finish. The ordinary project reader allows 2,560 MiB. These are cache limits. A process also needs weights, scratch space, staging memory, allocator capacity and other resources.

## Decisions to test

A 32,704-ID prompt has 16 balanced chunks of at most 2,044 rows. The last prompt ID is kept for prediction. Up to 30,660 rows can be shared on this workload. On the registered Mac, the allocator rounds the immutable prefix and each private branch separately to a multiple of 512 rows. Each row takes 46,080 bytes. The planner reserves 2,560 rows for chat and counts the old branch until its replacement commits.

The [independent replay](history.md) examines the 6 GiB pilot state. For the 32K independent path, even the first replacement holds 1,440 MiB, needs another 1,440 MiB and protects 112.5 MiB. A 2,560 MiB reader would have to defer the request. Later counterfactuals describe only those observed states. They cannot predict the actual trajectory after a refusal.

A separate executable built from `6a13916` uses the ordinary project reader with its default limit and a test-only observer. It calls the same C++ admission function. Every transition emits the actual planner report, then separate digests for every live branch immediately before and after the request. The Python replay reconstructs the exact token match, width, rounding, held allocations, provisional reservation, expected deferral and final slot identities.

| Action after loading two agents and one project chat | Expected shared rows | Required MiB including chat | Expected action |
| --- | ---: | ---: | --- |
| First changed token at offset 16,351 | 14,308 | 2,632.5 | Defer without emitting or mutating any branch |
| Change balanced chunk width while keeping the old mapping | 0 | 3,262.5 | Defer |
| First changed token at offset 16,352 | 16,352 | 2,542.5 | Commit slot 0 and preserve slots 1 and 2 |
| Restore original agent A, release only chat, retry offset 16,351 | 14,308 | 2,520.0 | Commit slot 0 and preserve slot 1 |
| Reset the whole synthetic project and submit a changed width | 0 | 1,575.0 | Read the full prompt privately |

These are predeclared expectations. The 8K control should complete all 11 requests. The 32K case expects nine completions and two deferrals. The model gets 64 greedy output IDs per admitted request. The preflight verifies the old slot remains charged. Deferrals must emit no output. A comparison fails if another slot changes, an old branch disappears without a release, or any successful output or active KV digest differs from the corresponding fresh control. The timing includes costly slot audits. It cannot establish throughput.

## Repeat the admission trial

Use a clean private worktree of the integration repository at `6a13916` for `LIMITS` and this research checkout for `RESEARCH`. Prepare the same `XCODE`, `PYTHON`, `TOKENIZER`, `OSCILLA_MODEL_DIR` and fresh synthetic fixtures described in the [replay guide](REPLAY.md). Each build and device command runs on AC under the host's exclusive lock. Use a new protected `OUT`. Keep the stamp in a trusted location before measuring.

~~~bash
cd "$LIMITS"
bash scripts/project/build.sh "$XCODE" ceiling ceiling
B="$LIMITS/.build/project/ceiling/project-probe"
STAMP=$("$PYTHON" -I -B -S scripts/project/registration.py register "$OUT/identity" --binary "$B")
cd "$RESEARCH"
S=scripts/project
N=32704
D="$OUT/trial-$N"
mkdir "$D"
PIN=$("$PYTHON" -I -B -S "$S/ceiling.py" pin "$N" --stamp "$STAMP" --sidecar "$OUT/identity")
echo "$STAMP" "$PIN"
for phase in controls edits
do
    "$PYTHON" -I -B "$S/variant.py" "$OUT/fixtures" "$D/$N-$phase" "$N" "$phase" --binary "$B"
done
"$PYTHON" -I -B "$S/ceiling.py" run "$N" --binary "$B" --sidecar "$OUT/identity" \
    --stamp "$STAMP" --root "$D" --fixtures "$OUT/fixtures" --pin "$PIN"
"$PYTHON" -I -B "$S/ceiling.py" replay "$N" --root "$D" --tokenizer "$TOKENIZER" --pin "$PIN"
~~~

Run again with `N=8192`. All three phases for each size must use the same binary. The [separate CPU queue simulation](../../../Research/ProjectScheduling/README.md) uses ephemeral chat and up to eight slots. The measured reader has three persistent slots and a reserve for an additional in-flight chat. The two workloads have different lifetimes. Neither validates automatic eviction or continuous batching.
