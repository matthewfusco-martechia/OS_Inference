# Can K32 preserve both answers after one public edit?

The four agent requests are previously scored documents. Only the public middle value changes. Each process reads the entire 32,704-token input again. The original A and B controls must reproduce **all 64 K32 predictions and their own active cache digests** from [SharedKeys](../../docs/prefill/project-cycle2/evidence/sharedk32-32704-01/verified.json). Also compare the untimed forced streams with [K32-02](../../docs/prefill/project-cycle2/evidence/k32-02/verified.json). The edits have no pre-existing K32 control. The fifth fresh request is an unscored, isolated chat ticket of 2,048 inputs and 256 predictions.

* The two [G64 edited controls](../../docs/prefill/project-cycle2/evidence/rc-32704-01/verified.json) capture the changed value. Both have a five-digit first numeric run. Preserve the original six-digit extraction and strict scores. Show run positions and occurrences separately to distinguish truncated digits from content errors. An obsolete value, a missing stop and an exact match are independent observations.
* A fresh quality pass needs a completed run, four correct stopped answers, original K32 state parity and a separate clean ticket. A completed run with a wrong answer fails this gate. The [quality checker](../ProjectRestoreKeyQuality/README.md) recomputes scores from full predictions. A process failure retains the verified prefix and guard. It has no timing credit.
* Keep archive access disabled. A passing fresh panel cannot establish restored state, isolation between loaded histories, responsiveness, unseen accuracy or production eligibility. The existing 2,560 MiB reservation [does not cover a full K32 midpoint restore](../ProjectRestorePitch/README.md). A geometry change requires its own proof.

## Reproduction

Use the [source overlay](../ProjectRestoreKeys/README.md) in a separate location and the serial service build. A coordinator must check the run environment, asset identities and exclusive device queue first. The collector refuses unrelated build receipts, duplicate attempts and archive options.

~~~sh
A=Research/ProjectRestoreKeyCheck
python3 -I -B -S "$A/test_study.py"
"$PYTHON" -I -B "$A/test_study.py" --tokenizer "$TOKENIZER"
"$PYTHON" -I -B "$A/study.py" replay "$SEALED" --pin "$REGISTRATION" --evidence "$EVIDENCE" --tokenizer "$TOKENIZER"
~~~

The linked test reconstructs the full cases from a pinned tokenizer. The report separately binds the published synthetic prompt digests and checks the raw measurements, stage receipts, state, clocks, ledger and decimal runs without a tokenizer. This secondary display check maps the known digit and space tokens only. The full tokenizer replay remains mandatory for accepting evidence, including checks on post-stop predictions and the unscored ticket.
