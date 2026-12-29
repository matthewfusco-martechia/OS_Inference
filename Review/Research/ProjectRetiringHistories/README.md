# Outstanding private histories at B admission

A removed slot is evidence about ownership. It does not establish the last physical use of a tensor. A timer, a process sample, a cache limit and an MLX active-byte decrease cannot provide that evidence either. This isolated source overlay adds a veto at two boundaries of [LiveAdmission](../ProjectLiveAdmission/README.md). **No launch, memory credit, new permission or change to a published study.**

## Published evidence

The [CPU replay](replay.py) authenticates only `inventory-32704-01` and `rc-8192-01` against fixed public index hashes. It checks both file inventories, the published reports, the original width inventory verifier on five jobs, all eleven K32/V64 budget outcomes and the capped phase records. Run the original catalog checks separately for the underlying trial and parent quality checks.

* In the 8,192-ID G64 archive the largest observed loaded process estimate is 9,694.252 MiB. The largest marked cache is 216.500 MiB under a 192 MiB MLX cache setting. These observations do not predict a 32K peak. The G64 stored row uses 46,080 bytes and its 2,560-row foreground reserve uses 112.5 MiB. K32/V64 uses 48,640 bytes and 118.75 MiB respectively.
* In K32/V64 job 03, B is cancelled after four callbacks. The ready tail had 2,044 active rows and **2,560 allocated rows**. B never committed that attempt. Its retry is admitted 534.079375 ms after the cancelled request ends. A, the public mapping and the ticket remain attached.
* In job 04, B is denied with zero callbacks at 3,182.5 MiB required. A has 32,731 active rows on a 32,768-row allocation. Its owner removes A but preserves the same chat. B's new admission occurs 3.112834 ms after the recorded logical release. No record in either path proves the detached backing was still present or already gone. These are **exposure examples**, not measured overruns.

At a 2,560 MiB KV ceiling, the exact capacity arithmetic is as follows. Only the first two nominal values are observed. The remaining numbers model the same requests with the indicated allocations. Each MiB is 1,048,576 bytes.

| Width and exit | Retry nominal MiB | Outstanding private capacity MiB | Required if fully outstanding MiB |
|---|---:|---:|---:|
| K32/V64, cancelled shared B | 1,805 | 118.75 | 1,923.75 |
| K32/V64, detached unshared A | 1,662.5 | 1,520 | 3,182.5 |
| G64 equivalent, cancelled shared B | 1,710 | 112.5 | 1,822.5 |
| G64 equivalent, detached unshared A | 1,575 | 1,440 | 3,015 |

A second interruption of B was **not observed** in these records. For a hypothetical 160-ID, 64-output ticket at that boundary, protect both the original paused request and its nested ticket. Retain the old committed chat once. B's original extra allocation enters the child's flight once, and the new ticket spends the existing reserve. Compare the two requirements independently. Do not sum them.

| Example outstanding layers from A | Short ticket MiB | Protected B MiB | B with one fewer such layer MiB |
|---|---:|---:|---:|
| 24 K32/V64 at 38 MiB each | 2,479.5 | 2,574.5 | 2,536.5 |
| 28 G64 at 36 MiB each | 2,493 | 2,583 | 2,547 |

The child alone could look affordable even after its parent becomes unsafe. This sensitivity calculation models possible overlap. Partial return never reduces the real pending charge in this prototype.

## Reproduction

Only Python 3.10+, the public Review scripts and the two public archives are needed for the default tests. From the review root run

```sh
D=Research/ProjectRetiringHistories
python3 -I -B -S "$D/replay.py"
python3 -I -B -S "$D/test_retirement.py" -v
python3 -I -B -S "$D/stage.py"
```

Supply the public engine source for one more identity check. These commands only hash the stock planner, reproduce its pinned K32 transformation and render an isolated gate in memory.

```sh
E="$PWD/Sources/OscillaEngine"
python3 -I -B -S "$D/test_retirement.py" --engine "$E" -v
python3 -I -B -S "$D/stage.py" --engine "$E"
```

The Python tests use an independent receipt state machine and source-order assertions. They cover disjoint and nested accounting, overflow, exact ceilings, delayed and regressing inventories, changed backing identities, duplicate, missing or wrong callbacks, wrong grant generation, zero and stale settlement and double payment. The separate CPU-only check covered 285 original host assertions with the overlay off and 596 retirement assertions with it on. The initial strict compile found an unused reserve constant inherited from the shortened issuer. The fixture now checks that the reserve equals 8,864 MiB at compile time.

## Integration contract

1. `stage.render()` returns replacement **bytes** for exactly `LiveAdmission.h` and `LiveAdmission.cpp`. The disabled branches contain the pinned originals. Only a new isolated host may define `OS_PROJECT_RETIRING_HISTORIES=1` consistently for all users of these files. The C++ authority interface and gate layout change under this switch. Use the original pair of G64 and K32 budget symbols and the original width, metrics and memory checks. Do not link a mixed set of headers or apply this overlay to an existing binary. The stock inventory reader has neither this veto nor the live gate.
2. A trusted, serialized owner supplies `Evidence.retiring` in **both** observe passes. Use the exact current request key, scope, checkpoint, binary, and complete disjoint device-wide detached-private bytes. Exclude all already attached KV, project mappings, paused extras and reserved future work. Never assume zero for an unobserved owner. The gate calls the same physical planner with only this additional amount in flight. With a paused child it reconstructs the parent, checks the full original extra and protects the larger requirement. Nonzero debt defers even when both fit. Missing or inconsistent observations deny. A blocked ledger cannot report zero later without advancing. Loss of coverage during a child attempt also prevents the paused owner from publishing. Existing current, identity, scratch and conditional debit checks must all remain active. The actual owner must confirm the same reservation and exposure atomically inside `acquire` and continuously invalidate a lost reservation through `current`.
3. Resolve earlier settlements before one selective detach. The actual gate derives the outgoing identity from its own pending transition. Only a single observed A or B detach, replacement, or interrupted RUN with an unpublished agent tail is supported. Anonymous charges, multiple removals, prefix release, child cleanup, mixed cancellation or unresolved teardown require independent cleanup and stay charged. No additional permission to drop state is supplied here.
4. The owner must have registered every native plane token at allocation, bound to the actual grant, slot and holder. Use nonrecycled IDs. `Authority::privateReturns` borrows a **cumulative** report from that registry on the serial owner lane. A complete batch contains all 240 unique tokens, precise byte extents, matching subjects and independent evidence of final allocator return. Neither a no-copy wrapper callback nor logical deallocation alone qualifies. Store a failure permanently in the registry if registration, custody, attribution or final return is ambiguous. Missing evidence can return false with an empty batch. Terminal failures set `failed`. Never call the gate from a callback, synthesize a token from a pointer, or reissue callbacks after cancellation. A partial, stale, ambiguous or unrelated return cannot pay any amount. An invalidated gate remains unavailable.
5. Complete returns only allow the original synchronous settlement attempt. An empty ACK leaves every charge pending. A stale or partial nonzero ACK quarantines the gate. A valid ACK must match the reader, generation, serial, pending bytes and a strictly newer ledger. Reconcile all remaining backings, allocator pools and scratch independently. No external call to the authority may debit or credit outside the owner transaction. Even a native allocation return does not establish OS page reclamation.

A complete trusted issuer does not exist in the two measured hosts. The safe operating result is to withhold the retry on unknown backing or scratch and to preserve the prior failure and original scores. The next useful native validation is a model-free holder retaining one final alias across an explicit release, then proving the exact final return and independent acknowledgment before the first permitted retry.

### Native CPU fixture

`stage.fixture()` returns an isolated synthetic CPU client derived from the original LiveAdmission test issuer. The client checks both widths, old-A detach, cancelled B and a nested late change to the device ledger. The issuer deliberately simulates final returns. Never include it in a real host. Run `python3 -I -B -S "$D/check.py" --engine "$E"` with the engine source path above. The [checker](check.py) stages the two guarded sources in temporary storage. It checks the C header in both modes, builds the two original budget implementations with separate symbols, then compiles and runs both C++17 clients. Warnings are errors. No model or GPU runs. The fixture supplies synthetic allocation receipts. Current hosts do not supply trusted final allocator returns, so this review does not authorize earlier admission.
