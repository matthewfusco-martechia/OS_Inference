# First unshared B control stopped the 32K screen

In `b-cross-32704-01`, index 00 emitted **ACTIVE**, a blank line, then
the four correct six-digit fields. It stopped naturally at 30 predictions.
The synthetic answer required only those numbers. The original
[whole-answer check](../ProjectPrefixCheck/check.py#L82) rejected the extra
word. Positional extraction scored 4/4, the answer was visible and there
were no malformed runs or foreign tickets. Never trim the label for credit.

This was a direct, unshared stock read in slot 1. One of 18 registered
processes was attempted. Zero controls were accepted, zero resident word
audits ran and zero matched pairs ran. There is no new comparison of
resident speed or accuracy. Keep the attempt stopped. Leave its original
files intact and do not resume or seal it.

## Offline proof

[reject.py](reject.py) accepts only the four pinned files of that attempt.
The portable archive contains two JSON files. Its plan carries digests
instead of prompts, tickets and prior control IDs. Its result preserves the
process and reader receipts with the emitted ID list removed. Replay
regenerates the exact original plan with the frozen fixture dependencies,
including the previously archived natural controls. It uses the pinned
tokenizer to reconstruct the one observed output shape in memory.
Both the ID digest and the SHA-256 of the complete original pending record
must match before scoring. The start and stderr bytes must match as well.
No token list, answer numbers, weight file, private path or KV payload
is included in this archive.

Replay requires the original checker to raise its specific rejection at
the original line. It independently checks later receipt invariants,
including the private reservation, final active digest consistency,
delivery and active count. The 71 memory polls peaked at 10.19 GiB with
zero missed polls and swap-outs. These are sampled figures. Hash matching
checks record consistency and cannot re-attest device execution.

## Commands

Use the coordinator checkout with the existing local tokenizer path T and
Python interpreter PY with `tokenizers`. No device or checkpoint is needed.
RAW is the untouched failed directory. OUT must be a fresh sibling.

~~~bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
R="$PWD/Research/ProjectPrefixRejection"
RAW="$PWD/.build/second/b-cross-32704-01"
OUT="$PWD/.build/second/b-cross-32704-01-rejected"
ORIGINAL=2b5894b77d443252f7cf566d6991780d256fe17a784099fefb36088cafbdc923
"$PY" -I -B "$R/test_reject.py" --raw "$RAW" --tokenizer "$T"
"$PY" -I -B "$R/reject.py" export "$RAW" "$OUT" --pin "$ORIGINAL" --tokenizer "$T"
~~~

For replay, OUT may be the catalog's archived `data` directory. Only these
two files, the tracked project-cycle2 sources and evidence, and T are used.

~~~bash
PIN=6120ab4b43726b229ef7679af380514b181243070414b2c74bfdd04deafaea03
SHA=9e0cb3085e167781412339cd88ce60633c1bfbe80e35d9cfffadd616b976e065
"$PY" -I -B "$R/reject.py" replay "$OUT" --pin "$PIN" --evidence "$SHA" --tokenizer "$T" --partial
"$PY" -I -B "$R/test_reject.py" --archive "$OUT" --tokenizer "$T"
~~~

The archive pin hashes its sanitized `plan.json`. The evidence digest
hashes the canonical sorted JSON map of both filenames to SHA-256 values,
including a trailing LF. A zero replay exit confirms the recorded rejection.
The report must retain nonempty `failures` and false `complete`, `advance`
and `release_qualified`. Import only as a stopped `prefix-rejection`
quality record using these archive receipts and `--stopped`.
