# Two-agent KV capacity and private chat

The [8K](../../docs/prefill/project-cycle2/evidence/c-smoke-8192-01/data/registry.json)
and [32K](../../docs/prefill/project-cycle2/evidence/c-smoke-32704-01/data/registry.json)
smoke studies used one model, two agents and a private chat on a serial lane.
The reader admitted up to **2,560 MiB of KV**, including **112.5 MiB reserved
for a new chat** during background admission. The sampled process limit was
12 GiB. Weights, intermediate tensors, workspaces and allocator slack have
separate costs.

## Recorded natural-stop runs

Each row is one fresh process with a private chat scheduled after 250 ms.
Agent A's 32K answer matched its incorrect control. The scheduled chat wait
runs to first visible output. Active KV is computed from audited token counts
with the shared prefix counted once. Reported capacity includes unused rows
on each committed allocation. The admission column is the largest accepted
requirement over the calls, including the applicable reserve.

| IDs | Record | Policy | Final slots | Active MiB | Capacity MiB | Admission MiB | Peak sample GiB | Chat ms |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 8,192 | 09 | Independent FIFO | A, B, chat | 728.26 | 787.5 | 877.5 | 9.747 | 20,394.5 |
| 8,192 | 11 | Shared FIFO | A, B, chat | 458.26 | 517.5 | 607.5 | 9.646 | 14,861.3 |
| 8,192 | 12 | Independent priority | A, B, chat | 728.26 | 787.5 | 900 | 9.808 | 199.5 |
| 8,192 | 10 | Shared priority | A, B, chat | 458.26 | 517.5 | 630 | 9.580 | 205.6 |
| 32,704 | 09 | Independent FIFO | B, chat | 1,445.67 | 1,462.5 | 1,552.5 | 10.531 | 112,405.5 |
| 32,704 | 11 | Shared FIFO | A, B, chat | 1,536.37 | 1,597.5 | 1,687.5 | 10.731 | 57,802.5 |
| 32,704 | 12 | Independent priority | B, chat | 1,445.67 | 1,462.5 | 1,575 | 10.232 | 254.6 |
| 32,704 | 10 | Shared priority | A, B, chat | 1,536.37 | 1,597.5 | 1,710 | 10.768 | 255.7 |

At 8K, sharing saved **270 MiB** for identical retained slots. At 32K only
the shared path retained both agents. The independent paths first required
2,992.5 MiB (FIFO) or 3,015 MiB (priority), so the engine deferred B with
zero callbacks. All previous branch digests survived the failed admission.
After A delivered its answer the test owner explicitly retired its 1,440 MiB
branch, preserved any chat, synchronized and retried B. The 32K comparison
returns null for same-slot savings.

The release calls took 24.3 and 17.9 ms respectively. The whole gaps between
agents, including the audits, took 1,011 and 956 ms. **Neither trace sampled
the release or the interval before retry.** Both following samples already
included B and about 4.99 GiB of wired mapped pages. A before/after footprint
subtraction cannot isolate the retired branch. Neither 32K priority run above
sampled the short chat itself. The separate 32K decode interruption in record
13 reached 11.110 GiB sampled. MLX peaks and process estimates overlap and
must remain separate. A sample below 12 GiB cannot bound a transient peak.

## Accounting and next check

The fixed host at 17f588fd uses 46,080 bytes per row. On this device a
16 KiB page gives 512-row prefix alignment. The private tails independently
round up to 512 rows with room for all 64 predictions. The public 30,660 rows
occupy 1,350 MiB. Each 32K matching agent needs a further 112.5 MiB. The 160-ID
private chat occupies 22.5 MiB. While A creates the prefix, the reservation
includes the larger of the temporary 90 MiB chunk and its subsequent tail.
The nested chat is charged for A's entire 1,462.5 MiB outstanding reservation
even before A publishes. Its own committed capacity of 22.5 MiB alone would
understate this peak requirement.

**Keep two background slots.** The existing host restricts agents to slots
0–1 and reserves slot 2 for chat. For a future separate three-agent host,
test one additional authorized same-prefix branch against the already
committed 32K A, B and short chat. With the existing reserve, it should
require 1,822.5 MiB and retain 1,710 MiB. Replacing one of those agents while
preserving the old result until commit should require 1,935 MiB, or 2,025
MiB with a full-size previous chat. An unrelated third full prompt against
the original A, B and chat requires 3,150 MiB and must defer without callbacks
or mutation. These are KV calculations only. Before raising a cap, require
distinct grants, exact per-slot results, cancellation during replacement,
unchanged original digests, actual peak and foreground service checks.

The relevant files at that revision are Sources/OscillaEngine/ProjectBudget.cpp
(allocation and reserve), Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift
lines 325–373, 482–522, 636–666 and 769–784 (release, admission and publication),
and Research/ProjectSession/CombinedContract.swift lines 73–99 and 140–168
(expected ledger and observed deferral). Record 08 also tests cancelling B,
retrying and revoking the reader. Its reported final slots were audited
before revocation. Logical invalidation does not establish physical erasure.

## Reproduce

~~~bash
python3 -I -B -S Research/ProjectAdmissionReview/review.py
python3 -I -B -S Research/ProjectAdmissionReview/test_review.py -v
~~~

The checker verifies both fixed seals and all file hashes, reconstructs
reservations and resident estimates, and compares each loaded job with its
standalone control and the sealed report. The original full study replay
remains authoritative for task scoring. No model, tokenizer or device is needed.
