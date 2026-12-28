# Fixed public prefix and separately balanced private chunks

This diagnostic tests one alternative prefill policy on the [same four synthetic requests](../ProjectReady/README.md). Both policies run in the same instrumented executable. Only B, which adds 64 prompt IDs, has a different sequence of chunk widths. Results describe these grants, lengths and prompts only.

| Seed | Public rows | Original B chunks | Anchored B chunks |
| --- | ---: | --- | --- |
| 8,192 | 6,144 | 5 × 1,651 | 3 × 2,048 then 1,056 and 1,055 |
| 32,704 | 30,660 | 15 × 2,048 then 2,047 | 15 × 2,044 then 1,054 and 1,053 |

Each list excludes the final logits ID. Every response has 64 forced predictions, with 63 additional active KV positions. The ordinary private chat has no shared rows or long prefill chunks. Anchored fresh runs compute every position independently. Loaded B and C each consume the entire authorized prefix and execute only the private residual. No partial grant or implicit reset is accepted.

## Collection

Start in the research checkout. Set PY to Python with tokenizers 0.22.2, XCODE to the absolute directory of the pinned release dependencies, M to the original aligned checkpoint, and F to the prepared ready fixtures. Reuse the exact earlier fixtures or generate them in a new private F. The native source revision and digest are frozen in anchor.py.

~~~bash
R=Research/ProjectAnchorCheck
T="$M/tokenizer.json"
P=../project-anchored/.build/project/anchored/project-probe
(cd ../project-anchored && bash scripts/project/build.sh "$XCODE" anchored anchored)
# Only when F does not already exist
"$PY" -I -B Research/ProjectReady/ready.py --repo . --tokenizer "$T" --output "$F"
"$PY" -I -B "$R/anchor_test.py" --tokenizer "$T"
~~~

Register a fresh private D and record the printed PIN externally for each N, 8192 and 32704. Set a separate new OUT for each package. Append `--repo PATH` when the trusted helper checkout is elsewhere. Init checks the native sources, dependencies, fixtures, binary and all ten checkpoint inputs. Run checks the binary, fixtures and checkpoint again on both sides of each process.

~~~bash
"$PY" -I -B "$R/anchor.py" init "$D" --n "$N" --binary "$P" --fixtures "$F" \
  --model "$M" --tokenizer "$T" --probe-repo ../project-anchored
~~~

Use the shared hardware lock on AC power. The lock supplies OS_CORE_QUEUE=1 and OS_LOCAL_M5_QUEUE=1. Run I from 0 through 9 once in order. Keep all redirected output and receipts outside D. A failure preserves the single-use marker.

| I | Route | Cases in order |
| --- | --- | --- |
| 0, 1, 2, 3 | anchor-original | Seed, short chat, B, C in separate fresh processes |
| 4, 5, 6, 7 | anchor-fresh | Seed, short chat, B, C in separate fresh processes |
| 8 | anchor-bc | Seed, short chat, B, C in one process |
| 9 | anchor-cb | Seed, short chat, C, B in one process |

~~~bash
"$PY" -I -B "$R/anchor.py" run "$D" "$I" --pin "$PIN" --binary "$P" \
  --fixtures "$F" --model "$M" --tokenizer "$T"
~~~

## Offline replay

Seal prints STAMP. Record it externally. Both commands recheck the complete observation set. Only the registered plan, synthetic predictions, numeric measurements, digests, registry and report are exported.

~~~bash
"$PY" -I -B "$R/anchor.py" seal "$D" "$OUT" --pin "$PIN" --tokenizer "$T"
"$PY" -I -B "$R/anchor.py" replay "$OUT" --stamp "$STAMP" --tokenizer "$T"
~~~

The offline bundle needs this folder, Research/ProjectReadyCheck/{check,audit}.py, Research/ProjectReady/{ready.py,manifest.json}, docs/prefill/project-verification/manifest.json, scripts/project/{support,workload,verify,report,chat,registration}.py and the pinned tokenizer. It needs no checkpoint weights, native build tree or earlier timing results. Source pins and local process records cannot attest which hardware actually ran the code.

## Reading the evidence

For each size the two loaded orders must match all 512 reference IDs and eight active-cache digests from the anchored fresh controls. The checker verifies the live slot map on both sides of every action, exact final states in either order, page-rounded capacities including prior slot 0 through commit, a 2,560 MiB cap and the private-chat reserve. Each reader must report the foreign-owner check. There is no permission to access another project's prefix. The synthetic short ticket has only the explicit private chat grant.

Original versus anchored fresh is a separate comparison. Baseline, chat and C must match exactly. A B difference is recorded with the first zero-based changed ID, pre-stop IDs and visible text equality, both stop positions and IDs, field changes, strict scores and active KV equality. Output agreement alone cannot establish cache identity. Missed polls and peaks at or above 12 GiB fail the separate sampling gate. Endpoint AC and zero observed system swapouts are required.

The reported pair times sum active B and C calls including internal audits. The reversed order checks state consistency. The earlier FIFO and bypass policies are modeled separately using the old ledger and explicit releases. Their input counts are arithmetic comparisons only. There are no measured queue waits, simulated owner delays, concurrency tests or release conclusions.
