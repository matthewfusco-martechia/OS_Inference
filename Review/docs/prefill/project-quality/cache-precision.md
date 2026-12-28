# Stock 32K cache precision diagnostic

The question is whether the same retrieval errors appear when the stock
14B CLI uses its BF16 cache. Hold the aligned Qwen3 4-bit weights,
4× YaRN settings, input IDs, 2,048 prefill step, 64 forced greedy
predictions, scoring and executable fixed. Give each measurement a new
process with no prefix reuse. The file cache may be warm.

The 4-bit branch stores affine4 keys and values in groups of 64. During
long prompt ingestion it expands earlier chunks and retains the current
chunk in BF16 for attention. The 16-bit branch uses the ordinary BF16
cache. The decode paths also differ. Both allocate 33,792 rows for this
request. Their cache allocations are 1,557,135,360 and 5,536,481,280
bytes. The comparison changes numerical behavior and cannot isolate an
individual prefill or decoding operation.

## Registered cases

Only the four original questions in the [wording manifest](manifest.json)
are used. The remaining four cases use the separate [project workload](../project-verification/manifest.json).

| Indices | Prompt | KV order |
| --- | --- | --- |
| 00, 01 | Archive dictionary | 4, 16 |
| 02, 03 | Archive logbook | 16, 4 |
| 04, 05 | Held-out dictionary | 16, 4 |
| 06, 07 | Held-out logbook | 4, 16 |
| 08, 09 | Project baseline | 4, 16 |
| 10, 11 | Agent A | 16, 4 |
| 12, 13 | Agent B | 16, 4 |
| 14, 15 | Chat | 4, 16 |

Each input has 32,704 IDs. The four project cases share the first
30,660 IDs and three release codes. They are related controls and their
scores remain separate from the station tasks. One pair per case can
localize changes on these documents but cannot establish general quality.

## Reproduction

Use the original stock CLI, the registered ten-file checkpoint in
`OSCILLA_MODEL_DIR`, macOS `web2` and Python with `tokenizers==0.22.2`.
Set `CLI` to the private stock binary and `RUN` to a fresh private folder.
The expected binary SHA-256 is
`7bde10beeacaffb3ce3ea487a7f522f91c68956d7ae2cb6efb7c2975631cec90`.

```sh
STUDY=scripts/project/kv_quality.py
python3 -I -B -S scripts/project/kv_quality_test.py
PIN=$("$PY" -I -B "$STUDY" init "$RUN" --cli "$CLI")
```

Keep the printed registration digest outside the folder. Acquire the
existing exclusive hardware lock around each invocation and require an
idle M5 Pro on AC. The runner checks the two queue flags supplied by the
outer controller, `OS_LOCAL_M5_QUEUE=1` and `OS_CORE_QUEUE=1`. It does
not acquire a second lock. Run indices 0 through 15 in order. Start
with the first pair to confirm both paths and their memory observations.

```sh
"$PY" -I -B "$STUDY" run "$RUN" --cli "$CLI" --pin "$PIN" --index "$I"
```

The preflight checks the registered 48 GiB host, free disk space, AC,
all ten model files, binary, prompt and zero additional swap-outs. The
runner checks power and swap-outs at polls and verifies the assets again
after exit. It records the shared project footprint sampler's aggregate
counters. The peak accounts for mapped wired pages once per snapshot.
Only a final failed poll with an observed process exit can be counted as
a possible exit race. The 4-bit sampled peak must stay below 12 GiB.
The 16-bit comparator may exceed that limit solely for this diagnostic.
Neither setting is eligible for release or timing qualification here.
A failed attempt remains in place. Use a fresh registration for a retry.

### Observed process exit and retry

The first run used plan `e796f5dbc55450b4f51075476d0af7e922886f20817f44d7ad71a455af3ce315`. Four requests produced complete traces. The next result file contained a full answer, but the host could not verify process exit immediately after a failed memory poll. Reject that run for both accuracy and memory conclusions. Its files remain isolated. A fresh registration uses plan `3ae770d31b941c01ff88f3f63a9db79aebfaf8125139ad8860e4f1d204326631` and restarts all 16 requests.

The sole plan change is the runner identity. The original interleaving, prompts, model, binary, metrics and gate remain fixed. On a failed sample, require a complete answer already on disk, a successful process exit within 250 ms, identical bytes after exit and a final missed poll timestamp after the predictions. A miss stays a miss. Reject any invalid recorded sample. Only a possible exit race is admissible.

## CPU replay

Only `RUN/records`, the scripts and manifests, archived controls and
the pinned tokenizer are needed. Keep prompts, raw answers and private
logs out of source control. The summary includes a digest covering the
registration, raw results and trace files. Save that digest as `EVIDENCE`
and supply it on subsequent replays.

```sh
TOKENIZER="$OSCILLA_MODEL_DIR/tokenizer.json"
"$PY" -I -B "$STUDY" replay "$RUN" --pin "$PIN" --tokenizer "$TOKENIZER"
"$PY" -I -B "$STUDY" replay "$RUN" --pin "$PIN" --tokenizer "$TOKENIZER" --evidence "$EVIDENCE"
```

For a compact review copy use `scripts/project/study_exports.py`. The precision export replaces both prompt IDs and the decoded text with null values and preserves the synthetic prediction IDs. Offline verification regenerates each registered prompt and decodes its output. It must reproduce the original file byte for byte against the result digest in the trace. The original verifier then rechecks the complete trace chain in a temporary directory. The synthetic output IDs can still be decoded. Never use this format to distribute private conversations.

Every echoed prompt must match its frozen hash. The archived 4-bit
answers must match all 128 prior predictions including those after a
stop. The ordinary official scorers use only visible output before
the first stop. Compare exact answers, extracted six-digit fields and
field gains or losses in the direction 4-bit to BF16. An error can
remain unchanged or change to a different incorrect field. Unfiltered
numeric-run diagnostics remain separate because a malformed first run
can shift all subsequent extracted fields. The report also distinguishes
changes confined to a stop or later predictions, checks project ticket
appearances even after the stop, and reports maximum sampled GiB per arm.
No score is derived from the CLI's rendered text or from latency.
