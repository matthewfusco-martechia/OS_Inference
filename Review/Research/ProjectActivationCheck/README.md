# Check for repeated work without authorizing reuse

A count can end an unpromising experiment before a new engine is built. The [cost model](../ProjectFreshElision/README.md) asks whether the best possible packing could eliminate 3% of the earlier measured request. Each [instrumented reader](../ProjectActivationCounts/README.md) samples eight BF16 words at four projection inputs in every multirow layer, counts distinct tuples in each chunk, and discards their contents. A distinct tuple proves that two full rows differ. A match proves nothing about the remaining channels.

One registered pair contains the two previously seen AC-02 dictionary inputs. Use fresh processes in order, 8,192 then 32,704 prompt IDs. There are 624 and 2,496 sites, respectively. Require the original marker, exact active prompt digest, 64 predicted IDs and all prior scores including 8/8 and **0/8** correct positions. These are G64 controls. Each launch starts at zero reused tokens.

* Two idle CPU readings must each reach 65% and the GPU reading must be at most 15% in one of at most three preflight checks. No launched job is retried. The same exclusive host guard applies to each index.
* Check the exact hardware, both Release builds, model files, storage and AC power. Sample every 0.75 seconds. Retain a confirmed exit race only within the existing 1.5 second gap limit. Hold at 12 GiB or any observed swap-out. A failure closes the study with its phase and scope. Never replace an earlier failed case with a later run.
* Account for all sites before applying the transferred GPU cost model at both granularities. Stop pursuing a length below 3% even when row checks and movement cost nothing. A larger bound could motivate a full-word equality study. **No count can authorize merging rows.** All recorded times include synchronization and are excluded from performance comparisons. The only activation data retained are aggregate counts.

## Repeat the offline tests

~~~sh
R=Research/ProjectActivationCheck
python3 -I -B -S "$R/test_study.py"
"$PY" -I -B "$R/test_study.py" --tokenizer "$TOKENIZER"
~~~

The second command additionally regenerates the two previously seen inputs with the registered tokenizer. Private parent products are only necessary for build and launch. The two earlier stage generators in scripts/first_read serve as source witnesses in this review. Building their original parents requires the separate registered M5 environment.

## Collect on the authorized host

Set S to the checked [build directory](../ProjectActivationCounts/README.md), PB to its original inputs, D to an unused absolute private directory under an existing parent, LOCK to the queue launcher, and PY to the registered Python environment. Keep the two pins outside the sealed directory. Use the original model through OSCILLA_MODEL_DIR. Only run starts a model. The queue owner must verify preconditions and inspect any failure.

~~~sh
set -eu
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
R=Research/ProjectActivationCheck/study.py
"$PY" -I -B "$R" init "$D" --pbench "$PB" --slot "$S" >"$D.pin"
pin=$(cat "$D.pin")
for i in 0 1; do
  bash "$LOCK" "$PY" -I -B "$R" run "$D" --pbench "$PB" --slot "$S" --pin "$pin" --index "$i" || break
done
"$PY" -I -B "$R" seal "$D" --pin "$pin" --out "$D.sealed" >"$D.verified"
stamp=$(python3 -I -B -S -c 'import json,sys; print(json.load(open(sys.argv[1]))["evidence"])' "$D.verified")
"$PY" -I -B "$R" replay "$D.sealed" --pin "$pin" --evidence "$stamp" | cmp - "$D.verified"
~~~

Sealing rejects an open launch, unknown file or unfilled index without a failure receipt. Replay compares the registered code, binary identities, attempt chain, two load clocks, raw marker digest, counters, counts, synthetic scores and resource traces. It launches no model and requires no saved activations.
