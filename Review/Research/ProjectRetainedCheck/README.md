# Verifying an interruption with an existing private chat

The [device probe](../ProjectRetainedChat/README.md) is a private research overlay. Start with an authorized 8K read by two agents sharing a prefix and an independent chat. The host releases both completed agents. A second pair can interrupt once for a private replacement. The old private turn was deliberately forced to 64 IDs. A new complete chat stops at seven. Their active caches must differ.

[contract.py](contract.py) reconstructs each choice from the [registered stop controls](../../docs/prefill/project-cycle/evidence/stop-8192/registry.json) and the [independent admission calculation](../ProjectCombinedCheck/design.py). Process clocks, output times and ledger values remain distinct. This design cannot measure normal chat latency or qualify the production reader.

| Interruption | Required callbacks across all turns | Successful commits | Final private chat | Final agent slots |
| --- | ---: | ---: | --- | --- |
| First synchronized layer | 183 | 6 | New | A and B |
| After A drains eight predictions | 183 | 6 | New | A and B |
| Cancel replacement at four callbacks | 180 | 5 | Previous | A and B |
| Cancel A after replacement commits | 135 | 4 | New | Empty |

These counts include the setup and partial streams. Each process checks all three slot digests or absences at five points. A cancelled turn must publish no state. No callback may run for a denied permit. The offer, replacement and resume must fall strictly inside the paused request. No prediction may cross the interruption.

During the interruption, charge 382.5 MiB for paused A, 22.5 MiB for the existing chat and 22.5 MiB for the replacement. These 427.5 MiB are rounded KV reservations. They do not represent process residency. A complete pair requires up to 630 MiB including the admission reserve. Each process separately requires the registered AC host, no swap-outs, zero missed samples, all gaps at most 1.5 s and all residency samples below 12 GiB.

## Reproduce the checks

Use the registered tokenizer. The tests below use synthetic clocks and exercise invalid receipts, denials, lost or excess predictions, slot mix-ups, mid-request cancellation and undercounted memory. They never launch the model.

~~~sh
R=Research/ProjectRetainedCheck
"$PYTHON" -I -B "$R/test_study.py" --tokenizer "$TOKENIZER"
"$PYTHON" -I -B "$R/study.py" replay "$DATA" --pin "$PLAN" --stamp "$STAMP" \
    --tokenizer "$TOKENIZER" --control "$CONTROL" "$CONTROL_PIN" "$CONTROL_STAMP"
~~~

[study.py](study.py) requires a complete [background-release receipt](../ProjectBackgroundCheck/README.md) in CONTROL. Replay validates that parent independently. Rebinding a trial to a different release record changes the plan. Invalid, noisy or incomplete parents block registration.

For a device experiment, use the original offline model and protected M5 queue from the release check. First stage, compile and verify the isolated sources. Supply the exact combined checkout, binary, fixtures and checkpoint. Create a fresh folder for each of layer, decode, cancel-chat and cancel-agent. Stop on the first failed check. Keep the lock for the entire registration and capture of each process.

~~~sh
set -eu
opts=(--profile "$MODE" --tokenizer "$TOKENIZER" --control "$CONTROL" "$CONTROL_PIN" "$CONTROL_STAMP"
      --native "$COMBINED" --model "$OSCILLA_MODEL_DIR" --fixtures "$FIXTURES" --binary "$SLOT/project-probe")
"$PYTHON" -I -B "$R/study.py" init "$DATA" "${opts[@]}" > "$DATA.pin"
"$PYTHON" -I -B "$R/study.py" capture "$DATA" "${opts[@]}" --pin "$(cat "$DATA.pin")" > "$DATA.verified"
~~~

Replay before import. Only the plan, start marker, synthetic events and trace enter the catalog. Private stderr stays local.
