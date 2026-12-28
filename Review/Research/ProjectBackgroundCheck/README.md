# Can an authorized release keep a private chat intact?

This one-process 8K contract tests the [opt-in Swift probe](../ProjectBackgroundProbe/README.md). Two agents complete turns on 6,144 shared public rows. Private chat independently commits twice. The second chat has identical bytes, but it must invalidate the old release ticket. The reader must also reject owner refusal, release replay and a call to the combined route while a chat remains. No callback may run on the denied route.

The only successful release retires both agent histories and their common prefix. The remaining private reservation is 22.5 MiB. Another ordinary read of A must start from zero, rebuild the complete mapping and leave chat unchanged. The five expected allocations are 382.5, 495, 517.5, 517.5 and 405 MiB. These are reservations. Process memory and MLX peak bytes have separate counters.

## Acceptance

The [checker](study.py) starts with the [original natural-stop controls](../../docs/prefill/project-cycle/evidence/stop-8192/registry.json) and the same tokenizer. It independently computes each admission including transient replacement and the private reservation. It requires all five streams including stop, all six three-slot snapshots including absences, monotonic callbacks, the exact approval count and a valid terminal acknowledgment. The five turns cover three distinct inputs and 98 predictions.

A complete trace also requires AC power, no swap-outs, no missed samples, gaps no larger than 1.5 s and every residency sample strictly below 12 GiB. The sampler can miss short peaks. This is a contract check on one synthetic session. The denials, extra audits and explicit synchronization preclude any claim about normal request times. It does not establish safety during a concurrent cancellation, authorize an outstanding submission or qualify a release build.

## Offline verification

Run from the review root with the pinned Python environment and tokenizer. The negative tests synthesize all clocks and memory samples. They never start a child process.

~~~sh
R=Research/ProjectBackgroundCheck
"$PYTHON" -I -B "$R/test_study.py" --tokenizer "$TOKENIZER"
"$PYTHON" -I -B "$R/study.py" replay "$DATA" --tokenizer "$TOKENIZER" --pin "$PLAN" --stamp "$STAMP"
~~~

## Device registration

Follow the [staging and build procedure](../ProjectBackgroundProbe/README.md) first. Supply the resulting absolute path to the binary. Hold the original M5 queue lock through both steps in the same shell. Keep the AC, charge, activity, storage and memory guards. A slot may be used once. Private diagnostics stay outside the review.

~~~sh
set -eu
R=Research/ProjectBackgroundCheck/study.py
opts=(--tokenizer "$TOKENIZER" --native "$COMBINED" --binary "$SLOT/project-probe" --model "$OSCILLA_MODEL_DIR" --fixtures "$FIXTURES")
"$PYTHON" -I -B "$R" init "$DATA" "${opts[@]}" > "$DATA.pin"
"$PYTHON" -I -B "$R" capture "$DATA" "${opts[@]}" --pin "$(cat "$DATA.pin")" > "$DATA.verified"
~~~

Verify the returned stamp offline before importing the four public files. Retain failed launches separately. The source check and the machine-specific collector require the original private benchmark checkouts. Public replay requires neither those sources nor the model.
