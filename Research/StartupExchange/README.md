# Startup limit review

**Decision — hold.** Keep the standard migration, engine, fallback and all spent
receipts intact. The candidate here starts with a compile-time error to prevent accidental use. It is an isolated
serial macOS arm64 source proposal and a receipt consistency check. Replay here
with `python3 -I -B -S checked.py` and `python3 -I -B -S test_checked.py -v`.
Seven offline tests passed. No Swift build, hardware test or binary provenance
verification. Use `verify_dependencies(mlx_swift_source)` to require all six local source hashes separately. The offline renderer requires only the repository. The
package pin is Apps/BaselineBench/Package.resolved lines 14–19,
MLX Swift 0.33.0 at 7ede4fd6d05f63305c1c0ebf4f8c1909a637c574. Require actual
link and object evidence again for any new host.

## Source findings

Paths below start in the pinned mlx-swift/Source directory.

* MLX/Memory.swift 65–73 and 251–275 serialize Swift callers. First access swaps
  the native limit with cacheMemory then restores it. Later getters return
  `_cacheLimit`. A setter records its request and discards native status.
  A check using only this getter can miss a change in the native limit.
* Cmlx/include/mlx/c/memory.h 30–40 has no cache-limit getter.
  Cmlx/mlx-c/mlx/c/memory.cpp 76–84 exposes status and the old value.
  Cmlx/mlx/mlx/backend/metal/allocator.cpp 45–84 and 234–247 initialize the
  device singleton, normally creating a 1 MiB heap, and exchange max_pool_size_
  under mutex. Its default is the truncated minimum of 1.5 times recommended
  working set and 95% of physical memory. Calling this before PromptReader
  advances device setup. Existing initialize_s excludes that work. Keep external
  spawn-to-exit coverage including the first allocator call and forbid timing credit.
* The same allocator lines 129–195 reuse buffers before trimming and may recycle
  a whole buffer when the existing pool is below the limit. Setting the limit
  neither frees the cache immediately nor bounds live allocations, wired bytes,
  KV capacity or process footprint. The original PromptReader.swift 68–69
  synchronizes and clears the cache at initialization completion.
* metal/allocator.h 26–39 and common/buffer_cache.h 101–103 read ordinary
  counters without the allocator lock. Avoid adding such reads around async work.
  The original end-of-result Probe.swift 349 peak check and independent process
  guards remain. No claim about synchronization of all streams. The native
  exchange locks individual operations only. A Swift task can suspend across
  reader initialization. Require one process, one reader and no concurrent
  allocator policy callers or Swift cache-limit consumers. Native changes bypass
  Swift's static cache. In particular, mlx-swift-lm/Libraries/MLXFoundationModels/
  MLXLanguageModel.swift 136–151 sets a separate 256 MiB policy. This module
  is absent from scripts/project/build.sh 70–85. Never extend this proposal
  to shared runtimes, alternative backends, VMs or other platforms by inference.

## Evidence and limits

The [8K](../../Review/docs/prefill/project-cycle2/evidence/rc-8192-01/index.json) and [32K](../../Review/docs/prefill/project-cycle2/evidence/rc-32704-01/index.json) indexes pin all 20 process records used here.
Phase 0 is **after** reader setup with 8,307,927,048 active bytes. All initial and
restored Swift readings are 48,962,627,174 bytes. Jobs 06–09 at both lengths
report 201,326,592 bytes between them. Maximum cached bytes at capped marks
were 227,016,736 and 258,140,676 respectively. Neither the 03/04 pilot's actual
setting nor the startup effect was observed. The separate rc-32704-01 verified
report preserves fresh-a, fresh-edited-a and fresh-edited-b quality failures.

The candidate invokes a checked zero exchange before any reader work, immediately
restores the old value and corroborates it by exchanging the same value. It
then applies min(original, 192 MiB). Each point checks the previous native value
using a same-value exchange. This is a write under lock and offers no proof
between points. Reject drift even though the exchange resets the requested value.
On ordinary errors restore best effort and reject. Forced termination has no
restoration proof. A starting limit at or below 192 MiB yields no treatment.

## Receipt boundary

Require a fresh independently reviewed registration, new source, object, command,
executable, collector and verifier pins and an unspent slot. Bind a fresh private
unlinked inherited OS_STARTUP17_PHASE_FD to each immutable attempt. Preserve
raw partial failures. Bind phase, uptime ns, requested bytes, returned bytes and
Darwin RSS high to the same child and verified monotonic timebase before closing
the receipt. Phase order is 0 original, 1 selected, 2 initialized, 3 pre-generation,
12 final audit and 13 restored. No fields may be added to old closed schemas.
Require every original resource, coverage, swap, power, identity, fallback and
quality guard. These additional records alone cannot admit a run.

The rendered host remains 8192-only. Require the original 64 IDs, zero reuse,
8255 active rows and exact digest for fresh then empty-archive recomputation.
For any effect comparison require new matched stock and instrumented uncapped
controls to isolate shifted initialization from the cap. A separate 32704
registration must reauthenticate the manifest, schedules, cases, model, allocations
and both routes. ProjectFallbackAudit/check.py 14–27 and 98–139 fix 8192.
The pinned v9-32704/project.json links fresh control row 0 and shared agent row 4.
They match 64 IDs including one-based stop positions 28 and 30, zero reuse and 32767
active rows (1509903360 bytes), with active digest and compact ID digest printed
by checked.py. Fresh allocated 1557135360 bytes and shared 1533542400 bytes.
The shared control supplies no empty-archive proof. Preserve separate long-context
quality gates, natural answers, prior correct cases and all previous failures.
The proposal supplies no evidence of historical equivalence, migration acceptance or AC-02 gains.
