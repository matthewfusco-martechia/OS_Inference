# Eight histories versus one live reader

The first scaling screen compared retained histories with a serial reader that released state after each request. It did not establish a gain over the existing live prefix match. This follow-up controls for that feature.

Use the same 16 synthetic inputs as the two-turn [replacement study](../../docs/prefill/project-cycle/evidence/scale-replace/verified.json). Each contains 8,192 IDs. The first 6,144 are public, with a distinct next token and a private ticket. Eight slots take two turns each in the same order. Every request is available at the start. Use one process, one loaded model, one computation lane and 64 forced greedy predictions per request. Compare retained histories, one ordinary live reader that overwrites its previous state, and release after each turn. The service clock includes the first complete read. Report full process time separately.

The six processes run in the order serial, live, shared, shared, live, serial. This is a repeatability check. Every prior reference ID and active cache digest must match, with all 96 answers correct. Check private tickets, final retained branches, swap-outs and sample coverage. To advance to more workloads, require at least twice the rate versus serial in both orders and sampled shared peaks below 12 GiB. For this initial screen we chose a limit of less than 5% extra service time versus the single live reader in both orders. This is an engineering decision for the experiment. It confers no release approval. Any wait at an application queue or p95 under background load needs its own test.

## Count both attempts

The first six-process comparison missed one memory poll 50 ms after the live reader returned its last audited response and 11 ms before process exit was recorded. It failed the no-miss rule. Keep this result and run the entire unchanged six-process registration once more as `eight-02`. Use the same inputs, executable, arm order and thresholds in a new directory. Keep both results regardless of the outcome and check that none of the twelve process traces are duplicates. The second capture closes the planned repeatability check.

## Reproduce

The research-only source change is [control.diff](control.diff), revision `a8ba022` based on `a0098c2`. Build the scale variant with the same pinned dependencies and register all 16 cases with `scripts/project/scale.py`. Supply the tokenizer, checked binary and prepared scale fixtures to `measure.py`. Run one index at a time on the M5 Pro queue, on AC power, in an unused private directory.

~~~bash
cmd=("$PYTHON" -I -B Research/ProjectEight/measure.py --tokenizer "$TOKENIZER")
pin=$("${cmd[@]}" init "$D" --binary "$BINARY")
for i in 0 1 2 3 4 5; do
    "${cmd[@]}" run "$D" --binary "$BINARY" --fixtures "$FIXTURES" --pin "$pin" --index "$i"
done
stamp=$("${cmd[@]}" seal "$D" "$OUTPUT" --pin "$pin")
"${cmd[@]}" replay "$OUTPUT" --stamp "$stamp"
~~~

This registration is `a227ab2218327338019d2a38696801dc9b314532e50441f12c35e51e1895b068`. Offline replay requires the registration, a trusted outer digest, the local tokenizer and the frozen earlier comparison. The separate test file adapts temporary inputs for negative checks. It never emits benchmark evidence.
