# Dictionary-only K32 observation

This is a new pair of fresh audits on the previously seen archive dictionary input. The earlier Fast-K32 attempt 07 failed during verification. Its unknown measurements remain unknown. This diagnostic cannot complete the earlier run, qualify timings, authorize confirmation or change a release decision.

The runner loads both sealed parent studies from `docs/prefill/project-cycle2/evidence`. It verifies K32-02 and the stopped fast-k32-01 package with the original pinned checker. It requires the exact same executable, stage, input, K32/V64 arithmetic, 64 forced IDs including post-stop positions and active KV layout. Index 0 uses the original job 06 native route and must reproduce its retained active state. Index 1 uses job 07's reference route and must reproduce the new native state. No other jobs are permitted.

## Registration and launch

Use the existing environment with Python 3.10 or newer, tokenizers 0.22.2, the original web2 dictionary and `OSCILLA_MODEL_DIR` pointing at the registered Qwen3-14B-4bit-128K profile. Set S to the existing Fast-K32 stage. D and EXPORT must be fresh private directories. From the repository root run

```sh
R=Research/ProjectDictionaryAudit/audit.py
T="$OSCILLA_MODEL_DIR/tokenizer.json"
"$PY" -I -B "$R" init "$D" --cli "$S/oscilla" --tokenizer "$T"
```

Record the printed plan SHA-256 as PIN outside the directory before launching. Only the device queue owner may run the next commands, under the exclusive M5 lock with both queue flags. Do not retry a started index. Run the second command only after the first exits zero.

```sh
"$PY" -I -B "$R" run "$D" --cli "$S/oscilla" --pin "$PIN" --index 0
"$PY" -I -B "$R" run "$D" --cli "$S/oscilla" --pin "$PIN" --index 1
```

The original capture path retains its 750 ms waits, AC and swap checks, successful-exit guard and first-party preflight and postflight attestations. A synced marker consumes the index before capture. Only after redaction, schema checks and stage re-attestation does the runner store the sanitized response and trace. The original verification step then runs. It still enforces the 1.5 s coverage limit, the 12 GiB sample ceiling and all parent checks.

## Seal and replay

Seal the pair after both launches or immediately after a recorded failure. An accepted first observation alone cannot seal. Record the emitted `evidence_sha256` as STAMP.

```sh
"$PY" -I -B "$R" seal "$D" --pin "$PIN" --tokenizer "$T" --out "$EXPORT"
"$PY" -I -B "$R" replay "$EXPORT" --pin "$PIN" --tokenizer "$T" --evidence "$STAMP"
python3 -I -B -S Research/ProjectDictionaryAudit/test_audit.py
```

On a recorded rejection, seal and replay print the bounded report and return 1. Registration or integrity errors return 2. A failed capture before the safe observation exists leaves only a fixed reason and exit status. A failed original verification after capture retains redacted bytes, numeric poll records, logical plane hashes and a reproducible reason code. A missing capture or review after an attempt is terminal. A sampling gap alone cannot identify what delayed a poll.

The offline bundle needs this folder, the two parent data directories, the pinned Python sources and manifests listed in [ProjectFastK32Check](../ProjectFastK32Check/README.md), the registered tokenizer and matching dictionary. Replay needs neither model weights nor the compiled stage. Tests stub the whole capture path in memory and write only disposable synthetic receipts.
