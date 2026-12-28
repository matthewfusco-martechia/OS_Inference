# One compatible job ahead of a blocked request

This CPU fixture asks whether a permitted follow-up can use a public prefix while an older request is waiting for memory. Both policies receive exactly the same four prepared prompts per size. Their differences are service order, reuse and explicit release points. The experiment assumes all work is ready, access remains valid, and the owner has approved replacement of slot 0. It measures no elapsed time.

## Reproduce

Set `PYTHON` to the interpreter with tokenizers 0.22.2 and `TOKENIZER` to the pinned tokenizer.json. Set `OUT` to a new directory. From this research checkout, use the sibling with the original workload as `--repo`. After copying the study there, use `--repo .` instead. The optional `--reader` argument checks the scheduler, matcher and budget source files at `888664cc3d97e8681d0f29c0c21ce7994b4ffa1b`.

```sh
D=Research/ProjectReady
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python3 -I -B -S "$D/test_ready.py"
"$PYTHON" -I -B "$D/test_ready.py" --repo ../project-session --tokenizer "$TOKENIZER"
"$PYTHON" -I -B "$D/ready.py" --repo ../project-session --tokenizer "$TOKENIZER" --output "$OUT"
python3 -I -B -S "$D/policy.py" --reader ../project-ready --fixtures "$OUT" | cmp - "$D/policy.json"
```

Omit `--output` to verify prompts in memory. Omit both optional arguments to `policy.py` to replay accounting from the pinned manifest alone. The generator checks the original workload source, support code, original manifest, tokenizer and exact new manifest. The output is the same manifest plus eight ID arrays under `<size>/<name>.json`. Keep private IDs and expected answers scoped to this synthetic evaluation.

## Requests and controls

* Seed slot 0 with the original baseline. Publish only the first 6,144 or 30,660 authorized tokens after all chunks complete. Its first read reuses zero rows. The manifest records potential reuse relative to the seed for every entry, including the baseline itself.
* Retain the original 128 or 160 ID private chat in slot 2. Grant no sharing. Its direct foreground call can spend the chat reserve. Later background work must leave room for the next chat.
* The older request B uses slot 1. Its 64-ID release handoff paragraph follows the original agent_b private header. The public prefix and the four requested facts stay intact. Its private ticket moves by 64 positions.
* The later request C is a separately authorized follow-up in slot 0. In the original agent_a question, the list now ends with “catalog, and imports”. The conjunction adds one ID. Its ticket differs from the seed's. No original ID was removed, retokenized or padded. The host must keep the previous slot 0 answer intact until successful commit.

These deliberate examples cross and retain a width boundary. They cannot estimate the frequency of either event in real requests. Use the exact prepared IDs with the original four-field scorer and private-ticket-only chat scorer. Generate 64 greedy IDs for each request. Check all outputs and active KV against the corresponding independent fresh control. Different valid representations of the same text are outside this test.

## Frozen CPU predictions

The model counts 46,080 bytes per KV position. With 16 KiB pages, both the mapping and each private tail round up independently to 512 rows. Reserve 2,560 rows for the next private chat. The ceiling is 2,560 MiB of KV. The replacement uses the full allowance for 64 generated IDs while its old branch stays charged. At most 63 generated positions have active KV after 64 predictions.

| Seed | B length and width | C length and width | B required | C required before release | Eligible order |
| --- | --- | --- | ---: | ---: | --- |
| 8,192 | 8,256 × 1,651 | 8,193 × 2,048 | 900 MiB | 1,012.5 MiB after B | Both serve B then C |
| 32,704 | 32,768 × 2,048 | 32,705 × 2,044 | 3,060 MiB | 1,710 MiB with B deferred | Bounded can serve C first |

At 8K both arms use the same order through the release barrier. At 32K both defer B without committing or allocating new KV. FIFO waits for explicit owner release of all state, runs B privately, waits for explicit release of slot 1, then runs C privately. The bounded arm admits only C ahead of B under its existing replacement grant, waits for release of all state, then runs B privately. These private runs create no shared mapping and require 1,575 MiB each. The two arms end with different live branches at 32K. Neither silently evicts a branch, and neither guarantees progress if an owner withholds release.

Both 8K arms process 18,625 input IDs including setup. The 32K totals are 98,337 for FIFO and 67,677 for bounded service. The difference is 30,660 public rows. A real test should compare active service for the same requests and report seed, chat and release overhead separately. The schedule assumes no particular waiting time. It cannot predict end-to-end queue delay or a speed ratio.

These are provisional decisions using known synthetic IDs and a modeled KV ledger. The real host must verify profile, actual tokenizer, identity, grants, sealed prefix, slot ownership, available memory and cancellation again at dispatch. A revoked grant blocks service. Cancellation or failed publication must preserve committed state. Enforce the global footprint and swap gates separately from the KV estimate.
