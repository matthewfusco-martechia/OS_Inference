# K32 coefficient fit transfer

This disabled research module tests a retention question. Can the same K32/V64 coefficient fit keep the six other previously correct 32K answers after restoring the two missed list requests? The code composes sources in memory and checks recorded measurements offline. It has no device, build or launch command.

## Published milestone

The archived K32 controls gave 61/64 correct positions and 8/10 exact stopped answers across ten distinct 32,704-ID inputs. The original logbook occurs in both K32-02 and order-01 and counts once. Multiple questions share text or facts. The sample cannot estimate accuracy on new documents.

The independently checked [fit parent](../../Review/docs/prefill/project-cycle2/evidence/fit-trial-01/verified.json) covers four requests on two documents. It retained 8/8 fields on each of two controls and repaired the other two, moving its subset from 29/32 fields and 2/4 strict to 32/32 and 4/4. Every fitted answer first stopped at index 55. The index is zero-based.

| Parent question | Prior fields | Fitted fields | First changed prediction | Changed among 64 |
|---|---:|---:|---|---:|
| Sham order | 6 | 8 | 42 | 22 |
| Second dictionary | 8 | 8 | None | 0 |
| Original order | 7 | 8 | 48 | 16 |
| Exchange order | 8 | 8 | 60, after the stop | 4 |

The parent check validates all 768 predictions and 5,760 active plane hash entries across twelve jobs. Row 05 retains one possible exit-only sampling miss. The [operand prerequisite](../../Review/docs/prefill/project-cycle2/evidence/fit-operand-02/verified.json) verified the synthetic arithmetic with single-round prompt handling. Neither result measures the additional six transfer questions. The 8,192-ID K32 baseline got 4/4 with a stop at 27 and has no fitted run in this protocol.

## Offline checks

From this directory run

```sh
python3 -I -B -S stage.py
python3 -I -B -S review.py --parents
python3 -I -B -S test_review.py
```

The parent command checks the published catalog registrations, pinned indexes, all raw file digests, original operand replay, primary report structure, pre-stop digit scores, plane and callback receipts, and sample and process clocks. Its JSON with final LF hashes to `d3971a0ba8d3cd32a70255336985c798abde2aa765ce9d69e3fbeef5f388cb8b`. This check uses no tokenizer and makes no new full-text or supervisor attestation. The tests use temporary synthetic records for transfer paths including interruption, drift, leakage, resource pressure and partial completion. No synthetic row is evidence.

### Replaying an eventual export

Supply the sanitized data directory, the two independently retained SHA-256 digests and the resolved physical tokenizer file. Use Python with the original tokenizers 0.22.2 package and macOS dictionary. The full check reconstructs redacted stdout in memory to verify each original native digest, replays both published prerequisites and runs the existing evaluators. It needs neither a model nor an executable.

```sh
python3 -I -B review.py --data "$DATA" --pin "$PLAN" --evidence "$EVIDENCE" --tokenizer "$TOKENIZER"
```

The plan digest authenticates the exact bytes of `plan.json`. The evidence digest authenticates a compact, sorted JSON map of file names to raw byte digests with a trailing LF. Include only the plan and contiguous numbered attempt, result, trace or failure records from that export. An attempt without an outcome spends the index. A torn result and trace pair, additional files or any continuation past failure cause rejection. A clean unfinished sequence can be inspected with `--partial`. Use `--stopped` to require an observed failure. Successful parsing can return a negative result. Preserve the first failure, previously observed scores and unattempted suffix. Only a complete clean inner chain receives a joined readout.

The Python API is `review.py` loaded with `runpy.run_path`. Call `replay(folder, pin, evidence, tokenizer, stopped=None, partial=False)` and then `summary(doc)` on that return value. A Boolean `stopped` must agree with the terminal condition. The compact summary includes measured modes and fit outcomes for each role, through-stop and forced-tail changes, missing work and four peak counters. It exposes no prompt, token stream, decoded text or file path. The original private build, cutover, exclusive lease, free space, checkpoint inventory and independently observed outer exits require separate operator attestation. An outer refusal or missing receipt blocks credit even when a prefix replays.

## Fixed protocol

All seven roles run fresh in off, shadow, fit order with one identical binary. The three bridge results must match the parent in all 64 IDs, both active roots and deterministic operand witnesses. They contribute zero additional questions.

| Indices | Registered name | Prior job | Required fitted EOS index | Historical full state |
|---|---|---|---:|---|
| 00–02 | `sham` | order-01 and fit-trial-01 | 55 | All three modes |
| 03–05 | `agent_a` | K32-02 14 | 27 | Yes |
| 06–08 | `agent_b` | K32-02 04 | 27 | Yes |
| 09–11 | `baseline` | K32-02 03 | 27 | Yes |
| 12–14 | `chat` | K32-02 17 | 27 | Fresh controls only |
| 15–17 | `archive_dictionary` | K32-02 11 | 55 | Yes |
| 18–20 | `held_out_logbook` | K32-02 09 | 55 | Fresh controls only |

The last role was already scored. Its historical name remains unchanged. No reserved panel or additional question is authorized. Every project file has a final LF and the four share 30,660 public IDs. The three station files omit the LF. The signed request bytes, metadata, order and offsets determine identity.

* Off and shadow must reproduce the original 64 greedy predictions including every post-stop ID. Compare the two active snapshots at 32,704 and 32,767 rows, all 240 logical planes each, including prefix immutability. Where available the historical roots must also agree. A fresh control cannot establish a missing historical state.
* Fitted responses require the original positional and strict scores, literal six-digit slots with single spaces, exact EOS 151645, and zero losses in position, literal slots or code presence. Scan the full response as well as the visible prefix for other private markers. Predictions after EOS receive no score. There is no supplied history or stop override.
* Require changed fitted operands in both readers, matching controls, active differences and intact same-input layer-zero code and value planes. The source specifies 640 extra dispatches per active mode and 4,480 guarded buffers. The witnesses sample 5,120 words per reader. They cannot establish every intermediate value. Fixed order and forced continuation preclude speed and natural-completion conclusions.
* Require AC, unchanged swaps, both CPU idle samples at least 65%, GPU at most 15%, at most 360 seconds, at least two samples, gaps at most 1.5 seconds and at most one confirmed exit-only miss. Sampled, MLX, resident and process-footprint peaks must each stay below 12 GiB. The 1,643,642,880-byte cache, 2,560-row future reserve, 32,768-byte witness and up to 8 MiB reported Metal scratch total at most 1,776,582,656 bytes under the 2,560 MiB KV cap. Other transient allocations and pools remain unbounded by this accounting.

Only 21 valid results can combine four parent and six additional answers. A clean screen remains descriptive on previously seen requests. It grants no release, service, timing or unseen-input eligibility.

## Source availability

`stage.py` reports the registered prompts and inventory coverage. Optional `stage.py --source "$SOURCE"` requires the eleven original f00d709 source files with exact relative names and hashes. The published Review snapshot has six matches, four different files and one missing file. The generator refuses incomplete inputs. An alternative API, `overlay(parent_files, parent_manifest_bytes)`, accepts the authenticated twelve-file FitRead output. Only the command allowlist, explicit opt-in and prompt digest framing change. Original generator and runner digests remain provenance fields of the frozen registration. This public checker never imports those files.

| Identity | SHA-256 |
|---|---|
| Operand index | `2410489f13f92ea83afea34165d226cf98ac45a67232a84cc1fb2537d83733b6` |
| Fit parent index | `e9381e8d585774d70da6b5b6df7c48a3d0be321fa2ec4455b8fb2ca6d05e30ef` |
| Parent stage | `fb5360e03e0f38f6523e64d2d6497bc979ffc0db5ecc66a757efd1f865a7a2b8` |
| Transfer stage | `05be5b78f5c6e5c05aa70a1134f82335d242a2b6bdecde5be152d97c21b83d4f` |
| Transfer output map | `9e3b4b9ba68ef36bddf72740e6758bf6874714f5e297642eb7d44a32f2d88306` |
