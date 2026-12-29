# Fresh M5 Pro request budget

**All 16 archived timed requests remain unbounded for dispatch.** A fresh CLI process must cover opening a checkpoint, initialization and the time through complete drain. The [earlier comparison](../ProjectAdaptiveDispatch/README.md) required a loaded reader. The [launch rehearsal](../ProjectAdaptiveLaunch/README.md) explains why that condition is unavailable inside a fresh child. This companion checks the additional costs and supplies no execution permission.

The workload is the checked [AC-02 panel](../../docs/prefill/project-cycle2/evidence/ac-02/data/records/plan.json), with a fresh process and potentially warm file cache. The four diagnostic launches retain their original validation but cannot be chosen. The 16 timed launches cover two known prompts, two lengths, two arms and both execution orders. The original, extended and resident-attention routes retain their separate binary, configuration and cache identities. There are no new timings.

## Reproduction

From the review root with Python 3.10+ and C++17, run these commands.

~~~sh
R=Research/ProjectColdAdmission
python3 -I -B -S "$R/replay.py"
python3 -I -B -S "$R/test_review.py" -v
~~~

The replay imports [the pinned setup and ticket constructor](../ProjectAdaptiveLaunch/launch.py), recomputes the original control and sample checks and verifies the exact generated [slot table](ColdSlots.h). It never calls the child launcher. The tests compile only the new CPU arithmetic, the [existing memory envelope](../ProjectMemoryEnvelope/MemoryEnvelope.cpp) and the unchanged ProjectBudget.cpp in a temporary directory here. The native test compares every ticket's output to the Python calculation and checks refusal, overlap, overflow, expiry, wrong route and one-byte limits. Use --engine with an absolute path to Sources/OscillaEngine for a split checkout, or --python-only for tests without a compiler.

### Optional timed state

Use this only with a completed sealed [ProjectTimedState](../ProjectTimedState/README.md) study and its two independently retained digests.

~~~sh
python3 -I -B -S "$R/replay.py" --timed "$SEALED" --pin "$PIN" --evidence "$STAMP"
~~~

The function `timed_state(folder, pin, evidence)` in [replay.py](replay.py) replays all eight observations, binds the parent jobs and rechecks the raw records by digest. Missing, failed, altered or incomplete panels fail closed. It reports the setup-to-ready and entry-to-turn clocks, post-drain active hashes, quality and observed process maxima separately. These are instrumented binaries. Their observations cannot raise or lower a reservation for a different binary. Only synthetic fixtures exercise this optional interface here. A caller must independently authenticate the two pins and source of the records.

## Measured versus charged

The 401 samples use the [original residency estimator](../../scripts/first_read/memory_samples.py). This combines total counters with extra mapped wired bytes. It does not isolate model pages or capture the full loading peak. Use the larger of the historical estimate, reported RSS and CLI allocation as a **veto threshold**. Take the worst estimate for the same binary and length across both prompts and repeats. Adding the entire KV allocation on top of the measured process would double-count its resident portion.

| Input | Route | Peak estimate in bytes | Maximum margin under strict process cutoff in bytes | Example host margin in bytes |
|---:|---|---:|---:|---:|
| 8,192 | ref | 10,236,822,584 | 2,648,079,303 | 1,456,372,680 |
| 8,192 | m5extended | 10,229,449,760 | 2,655,452,127 | 1,463,745,504 |
| 32,704 | ref | 11,488,494,624 | 1,396,407,263 | 204,700,640 |
| 32,704 | m5attnl | 11,757,569,056 | 1,127,332,831 | −64,373,792 |

The process cutoff is strictly below 12 GiB. Its maximum comparison margin subtracts one byte and the observed veto threshold. The independent *example* host quota is 12 GiB inclusive with 960 MiB for other commitments and 64 MiB of future foreground scratch, plus 112.5 MiB protected chat KV. These example reservations were never measured. At that quota the longer alternative is already short by about 61.4 MiB. The original has about 195.2 MiB left before unobserved costs. Neither establishes actual free memory, sufficient scratch or a guaranteed future peak on the archived 48 GiB device.

Each G64 row is 46,080 bytes. The unchanged stock planner rounds the prompt plus 64 predictions to 8,704 or 32,768 rows. The CLI allocated another 1,024 rows, exactly 45 MiB, in both arms. Charge the latter once to both the KV and total budgets. The required KV including 2,560 protected chat rows is 540 MiB or 1,597.5 MiB under the ordinary inclusive 2,560 MiB ceiling. The n+63 logical active sizes of 380,390,400 or 1,509,903,360 bytes are derived from the output contract. They are not measurements of the original timed process's final tensors.

## Native interface

[ColdAdmission.h](ColdAdmission.h) exposes `osc::research::cold::inspect(request, scenario)`. The caller owns the strings and the canonical IDs throughout the call. Only the trusted owner can resolve an AC ticket, its reservation and the actual still-unspent request. The table pins the serialized ticket digest from ProjectAdaptiveLaunch.prepare, including the slot, document, arm, settings and fallback. A digest is an identifier, never a credential.

* A request must bind a current device, owner, generation, ledger revision, lease and request to one ticket, actual G64 build, original AC checkpoint and prompt, unshared cold geometry, 64 forced IDs, AC power and a serialized lane. A stale snapshot, changed limits, duplicate class IDs or arithmetic overflow is invalid. Prior committed, attempted or indeterminate attempts must set unspent to false and cannot be reconsidered.
* Without a scenario, the checker returns NotBounded or a refusal. An observation is never a scenario. In a partial scenario, confirmed other host commitments and protected chat scratch still reduce the available quota even if initialization costs are unknown. Any required missing class prevents a positive arithmetic comparison.
* Each scenario includes two page-rounded model backing allowances, fixed child overhead, temporary load bytes including any distinct second copy, initialization, peak route scratch, simultaneous outside reservations, protected foreground scratch and both KV identities. Nonzero canonical backing IDs must be distinct. No trusted provider of disjoint upper bounds exists here. A program choosing plausible numbers or new IDs cannot establish physical disjointness.
* Child charge equals both model allowances plus fixed, load, initialization, route scratch and actual physical KV. Assume overlap until a verified lifetime boundary permits a different calculation. Whole-host charge adds other reservations, chat scratch and protected chat KV only once. The checker rejects a child allowance below the measured veto threshold even when the host quota has room. An exact inclusive host or KV limit fits the arithmetic. The process allowance must be at least one byte below the process cutoff.
* The strongest result is **ScenarioOnly**. No state is consumed, no output is accepted and no command, reservation or permit is issued. A real host would still need a separately validated bound provider, an authorization and lock owner, atomic single-use consumption before spawn and custody through drain or confirmed non-start. The control must pass independently on its own ticket. There is no automatic retry, branch switch, or fallback on an uncertain start.

Keep the correctness gate open. Each arm had only two of four exact answers at 8K and zero of four at 32K. A useful next observation would separate cold model open, setup, prefill and drain by phase and backing identity in the same executable. A sampled maximum or an initialization duration cannot certify an upper bound.

## Source bindings

* AC-02 plan SHA-256 is 4807d7a5e5fdde634b44b98bc7e18cfc9f606ad1c7fdbfad8fe4fc6ac31ec440.
* ColdSlots.h SHA-256 is cac151ce4ba601db5d086241978693413cb6160e944b61d191b6c675847508db.
* ProjectAdaptiveLaunch/launch.py SHA-256 is efb6d19a49b7ee547f6b21a89e39219a2656c02d5441d4dd1684f0e456a738e1.
* The optional ProjectTimedState/study.py SHA-256 is b94b2be873e89fd4c0e855db27679e0aaff5bc75be67b0ce9d2d56606f2ab584.
