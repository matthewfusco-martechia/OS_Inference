# How often does a 32K answer lose just its last field?

**One of ten failed profile and question combinations** stops after an otherwise perfect list with one field left. Seven replies contain fewer digit runs than requested. Four of those already contain the final requested code in an earlier position. The original K32 logbook is the only terminal-only miss.

Run from the repository root with Python 3.10 or newer. Both commands use the standard library and read only pinned, published evidence.

```sh
python3 -I -B -S Research/ProjectStrictAttribution/review.py
python3 -I -B -S Research/ProjectStrictAttribution/test_review.py -v
```

For integration call `runpy.run_path("Research/ProjectStrictAttribution/review.py")["review"]()`. An optional argument supplies the directory containing the evidence folders. This is a focused score and identity check. Primary resource, admission and timing gates still apply.

## Counts and failure evidence

The 98 checked replies cover 12 exact document and question demands. Eight fail on at least one observed profile. The paired subset has 10 demands covering 64 fields per profile. K32/V64 recovers four strict answers, retains four and misses the original and sham orders in common with G64. Both additional midpoint edits have G64 evidence only.

| Scope | Strict with stop | Reached stop | Original positions | Raw positions | Present anywhere |
|---|---:|---:|---:|---:|---:|
| Paired G64 | 4/10 | 7/10 | 36/64 | 45/64 | 50/64 |
| Paired K32/V64 | 8/10 | 10/10 | 61/64 | 61/64 | 62/64 |
| G64 including both edits | 4/12 | 9/12 | 36/72 | 49/72 | 55/72 |

The original scorer requires the whole whitespace-split pre-stop answer to equal the ordered list. It grades positions after extracting isolated six-digit numbers. On G64, 13 of 36 missed positions actually have the right code at the raw digit-run position. Filtering malformed runs shifts those scores. Six further codes are present elsewhere. The remaining 17 are absent as complete numbers. Neither diagnostic changes credit.

| Failure | First difference from plain form, zero-based | Measured outcome |
|---|---:|---|
| G64 logbook, original and both reordered forms | 0 | Labels and no stop by 64. The exchange already contains the final requested code early. |
| G64 project chat | 0 | Leading text and a seven-digit first run. Its six-digit prefix earns no credit. |
| G64 archive dictionary | 4 | Seven-digit first run. Six raw positions survive, zero original positions survive. |
| G64 agent A | 4 | Wrong six-digit literal, then late and private values one slot early. |
| G64 edited A and B | 5 | Five-digit first run. Both contain the edited middle code and the private code. |
| K32 sham | 42 | Elm in Birch’s slot. Stopping at 48 follows that substitution. |
| K32 original | 48 | Seven correct fields and stop. Elm is absent. |

The first difference compares visible pieces with a single-space rendering for description only. The exact scorer accepts whitespace variation. A cap leaves the ungenerated suffix unknown. Error tags use cap first, then stopped exact, final-only omission, formatting alone, malformed width, foreign numeric literal or remaining identity and order errors. Flags preserve overlapping symptoms.

## Evidence boundaries

The deduplication key is the full SHA-256 of the registered prompt file, including question order and private role text. Every repeat must agree on name and ordered rubric. A separate profile column keeps different predictions on one demand. The original order is shared by [K32-02](../../docs/prefill/project-cycle2/evidence/k32-02/index.json) and [order-01](../../docs/prefill/project-cycle2/evidence/order-01/index.json). Renamed second dictionary and logbook entries in the old registry were already scored. No new confirmation case enters. Multiple demands share source material.

* The 54 solo and 16 service or save forced replies each contain 64 free greedy predictions. Scoring stops before the first ordinary stop. Repetition requires equality of all 64 IDs. The 28 separate natural replies cover only project A and B and require the exact inclusive stopped prefix. The two streams have different logical cache lengths.
* AC-02 original and optimized routes repeat the G64 archive dictionary and logbook misses. Fast-K32-02 reference and native routes repeat the original K32 logbook miss. G64 combined smoke and the capped restore study repeat agent A’s error. Shared K32 reproduces its correct A and B anchors. Matching an output across routes says nothing about identical internal arithmetic. Active digests are checked only where the same profile, prompt, stopping policy and logical digest layout are observed.
* The capped edits each have one fresh control and at least one served replay. Deferred attempts, aborted prefixes, short tickets, schema assistance and supplied answers never count as completed long replies. No order study establishes true natural process timing. The three supplemental reports below add zero observations to the denominator.

## Next discriminating test

The [last-key](../../docs/prefill/project-cycle2/evidence/early-02/verified.json) and [last-value](../../docs/prefill/project-cycle2/evidence/tailv-01/verified.json) sham arms stop at 48. Only the value change alters an ID, at 63 after stop. [Changing V width throughout](../../docs/prefill/project-cycle2/evidence/digit-01/verified.json) on the original order trades Birch for Elm and changes history at 43. It cannot isolate the decision at 48.

If the [older-key control](../ProjectOlderKeys/README.md) provides an intact negative, test **older prompt values only during native decode**. Reuse its six layer midpoints, rows 0 through 32,639 and the same K32/V64 writes. A 382.5 MiB BF16 V sidecar would need its own lifetime, witness, reserve and process-peak checks. Hold above the 2,560 MiB ledger or at 12 GiB process peak. Run sham reference, non-consuming shadow, then the value reader. Require matching original IDs, active planes and identical prefill, proof of actual changed operands, and an exact free answer with the first changed ID at 42. Stop for any failure. Only after success protect the second dictionary and exchange, and require recovery on the original with unchanged IDs 0–47. No assisted continuation, timing credit or release decision follows from this analysis.
