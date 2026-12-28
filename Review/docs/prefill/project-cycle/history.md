# Private-history replay

Run this check from the research checkout with the original synthetic ID files.
It uses the standard Python library only. The fixture materializer is documented
in [REPLAY.md](REPLAY.md). No weights, prompt text or outputs are exported.

~~~sh
s=scripts/project
f=.build/project/fixtures
e=docs/prefill/project-cycle/evidence
python3 -I -B -S "$s/history_replay.py" --fixtures "$f" --evidence "$e"
python3 -I -B -S "$s/history_replay_test.py" --fixtures "$f" --evidence "$e"
~~~

The first command pins both registries and independently hashes their classic
plans, rows and trace files. It ignores the primary reports. Each fixture must
match the frozen manifest. The check derives the first differing ID, balanced
width and last authorized full chunk. Eligibility is the half-open interval
`[0, eligible_end)` against the original public baseline. The live path uses
the actual previous prompt. The token that produces the first logits stays
out of the reusable interval.

| Check | v4 at 8,192 | v6 at 32,704 |
|---|---:|---:|
| Complete matched non-fresh responses | 35 | 16 |
| Matching output IDs including post-stop | 2,240 | 1,024 |
| Maximum authorized shared IDs | 6,144 | 30,660 |
| Reused IDs on restart with a boundary edit | 4,096 | 16,352 |
| Observed cancellation and retry pairs | 2 | 0 |
| Observed scope-denial flags | 1 | 0 |

The shorter study also reused 2,048, 4,096 and 4,096 IDs for edits one token
before, at and after the boundary. The width change to 1,645 allowed zero
reuse despite 8,136 identical IDs. The longer fixtures would allow 14,308,
16,352 and 16,352 IDs for those edits. Only the restart at the middle position
was measured there. Neither bundle contains the missing or damaged archive
phase. The test suite exercises those record forms in memory.

The 32K independent reader used a 6 GiB experimental KV allowance. With
16 KiB pages, 512-row allocation steps and 2,560 rows reserved for chat, the
recorded states require 2,992.5 MiB for each agent and 4,432.5 MiB for chat.
Replacement keeps the old slot until commit. At its ordinary 2,560 MiB limit
the reader would have to defer the first replacement. Subsequent figures
assume the recorded pilot states. Process peaks and admission costs differ.

## Recheck release revision 32e6b3b

For raw data supply complete phases of one length and binary at a time. Use
`v7par.registration.json` for the parallel fingerprint probe. The two
registrations have separate pins. Include controls and any fresh cases needed
by each phase, especially `edits` when checking `miss`. Supply only completed
phases. Omitted phases stay pending. Record the printed evidence digest and
pass it back as `--pin` on the next raw replay.

~~~sh
d=.build/project/cycle7
python3 -I -B -S "$s/history_replay.py" --fixtures "$f" \
  --registration "$e/v7.registration.json" \
  --phases "$d/8192-controls" "$d/8192-restart"
python3 -I -B -S "$s/history_replay.py" --fixtures "$f" \
  --bundle "$BUNDLE" --pin "$REGISTRY_SHA"
~~~

## Limits of the record

A scope switch used an identical prompt in another project under the same
synthetic account. The prompt itself contains the same private ticket.
A denial flag and zero reuse cannot identify the source of identical data,
establish the absence of callbacks or prove cross-account isolation.
The check scans the digit tokens of other synthetic tickets, including
after stops. It cannot detect every paraphrase or side channel.

The cancellation records contain a preservation flag and zero or four IDs.
The peer and retry must equal the previous complete responses and fresh
controls. These turns can be recomputed. The records omit the immediate
before-and-after branch bytes, so equality cannot prove rollback or erasure.
An absent file and a rejected file share one fallback reason. The command
identifies the intended stimulus. No file contents, underlying storage events,
device attestation or signed-host behavior can be inferred from these rows.
