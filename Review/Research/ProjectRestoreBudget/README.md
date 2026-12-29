# Allocate the verified midpoint prefix

**The value is extra admission at 32K.** The ordinary 2,560 MiB KV quota already covers the edited request and an interrupting foreground chat at both lengths. Keeping that chat and the edited slot through a second matching 32K request would need 3,060 MiB today. A mapping sized to the authenticated hit would require 2,430 MiB. The saved capacity does not establish a comparable reduction in physical memory. The v9 processes used an experimental 6 GiB KV ceiling.

## Offline replay

From the review root with Python 3, including a relocated Review directory, run

~~~sh
D=Research/ProjectRestoreBudget
python3 -I -B -S "$D/test_budget.py" -v
python3 -I -B -S "$D/budget.py"
~~~

The only inputs are the two pinned v9 project.json files under docs/prefill/project-cycle/evidence and their hashed controls and restart plans, results and selected process traces. Use --evidence PATH to point the report at a relocated evidence directory. When native sources are available add --engine Sources/OscillaEngine to require the pinned C++ planner, header, prefix mapping and chat guard. This performs no build. The Python arithmetic mirrors their empty-session restore and subsequent RUN and CHAT cases. It cannot authorize a request.

## Capacity decision

All entries below are MiB. Pairs give stock then fit. Each request includes room for all 64 predictions. The last prediction has no KV yet, leaving 63 extra active rows. The two 64-ID midpoint responses each matched their own fresh control, active digest and frozen exact score. The original planner first preflights the empty mapping, then charges it as held when adding the suffix. Summing both admissions would double-count it.

| Charge or minimum KV ceiling | 8,192 | 32,704 |
|---|---:|---:|
| Rounded mapping | 270 → 180 | 1,350 → 720 |
| First private capacity, unchanged | 202.5 | 742.5 |
| Committed KV, measured stock → predicted fit | 472.5 → 382.5 | 2,092.5 → 1,462.5 |
| Mapping alone with reserve | 382.5 → 292.5 | 1,462.5 → 832.5 |
| Turn including one maximum interruption | 585 → 495 | 2,205 → 1,575 |
| Maximum chat as a separate RUN after the turn | 697.5 → 607.5 | 2,317.5 → 1,687.5 |
| Next matched turn, no chat kept | 787.5 → 697.5 | 2,947.5 → 2,317.5 |
| Next matched turn, 512-row chat kept | 810 → 720 | 2,970 → 2,340 |
| Next matched turn, maximum chat kept | 900 → 810 | 3,060 → 2,430 |
| Next zero-hit turn, maximum chat kept | 1,080 → 990 | 3,757.5 → 3,127.5 |
| Destination pages intersected by prefix imports | 190 → 180 | 730 → 720 |

The report gives exact fit-only intervals in bytes, **[fit, stock)**. Equality admits. The midpoint turn plus one interrupting chat changes from defer to admit for budgets in [495, 585) MiB and [1,575, 2,205) MiB. Passing mapping preflight alone cannot guarantee enough room for the suffix. No chart entry proves completion under either tighter quota.

* Each KV row is 40 layers × 8 heads × K and V × (64 packed + 4 scale + 4 bias) bytes. The 16 KiB page assumption rounds the mapping to a multiple of 512 rows. Each private tail rounds independently to 512. The permitted cap is 3 × 2,048 or 15 × 2,044 rows. Only 2 or 8 chunks match. For 32K this gives a new public pitch of 16,384 for 16,352 valid rows. The private pitch remains 16,896. The original logical active bytes are unchanged.
* In the inspected ProjectReader.generateLocked, only an interrupting slot-2 chat spends the 2,560-row reserve. The paused background keeps its full tail charged. A 2,048-ID chat with 256 outputs fills the rounded reserve. A short private chat with at most 512 total positions occupies 22.5 MiB. The next background must renew the reserve and keep both prior slots until commit. The separate RUN row covers a noninterrupting call on this source version.
* With a maximum retained chat, the next 32K job needs at least seven matching chunks (14,308 rows) under fit at the ordinary quota. Six chunks require 2,610 MiB. With a short chat, six suffice. Stock cannot admit the next 32K job even on a full eight-chunk match. No prior release, slot eviction or sharing of a private suffix is assumed.
* ProjectPrefix.cpp imports each active plane one head at a time into anonymous memory. The page calculation unions the eight strided destination spans in each plane, assuming a clean midpoint mismatch before any layer of the next chunk. The suffix can occupy unaccessed virtual pages. The 90 and 630 MiB quota differences translate to **10 MiB less destination page span** in both cases. This excludes other touches, pinning, scratch, buffers, weights and allocator behavior. Neither mapping size nor touched span measures resident savings.

## What must be measured

The stock edit read 188,746,152 and 753,509,712 bytes. A fit pass over 3 or 9 authenticated digests including the first mismatch adds 180 or 540 logical bytes. On a full hit it adds 180 or 900 bytes for **zero** capacity savings. The shared 52-byte header is read once. Each reached digest costs 32 + 28 bytes. Each matching chunk additionally reads 40 × (1,152 × width + 28) bytes. A physical seek, page fault, verification or lease check can cost far more than a linear byte estimate suggests.

The clocks array order is spawn to first visible text, then spawn to process exit. The warm-file stock midpoint restore interval was 41.517 or 155.551 ms. Fresh minus reopened through these two endpoints was 1.437 / 1.432 s and 17.017 / 17.010 s. For a new save followed by this return, subtract the larger of the measured initial save premium and the fingerprint plus write interval, once. That leaves **−1.403 / −1.407 s** and **+13.900 / +13.893 s** before any extra cost. The latter is a sensitivity budget against two fresh visits, never a tolerable regression against stock. With an existing archive there is no new save charge. The old initial premium is reported separately. One observation cannot price a cold scan or speed regression.

For an already verified ProjectRestoreFitCheck replay, the optional cross-check is

~~~sh
python3 -I -B -S "$D/budget.py" --fit "$REPLAY_JSON" "$PLAN_PIN" "$EVIDENCE_SHA"
~~~

It checks completed status, identifiers, six ordered rows, the v9 prompts, predictions and active hashes, full and midpoint charges, fallback, byte counts and nested scan clock. It trusts the collector's verification of file custody, model identity and physical traces. A copy of summary JSON alone cannot authenticate a launch. The pilot cannot validate a chat or a second request under the tighter quota. The scan is already inside restore time. Compare full and edited paired clocks separately.

Require a stable granted archive throughout preflight and sequential import, identical cumulative token digests, all 40 authenticated layers per completed chunk, authorization and cancellation checks before publication, and no prefix on a changed scan or failed validation. A denial or budget deferral cannot become unauthorized fresh work. Recheck process samples, swap and workspace separately. The larger v9 study reached 13.023 GiB at 32K and failed agent A and chat. The fresh 32K baseline had a missed poll. The new ledger does not change any score, prove recovery or qualify a release.
