# Two private readers with one read-only checkpoint

**Decision.** Keep dispatch disabled. A separate Willow reader can count the mapped spans once in the planning calculation only after the native peer check and two matching pointer and length checks. There is no memory qualification or launch authority from this calculation. The two-independent-mapping refusal in SeparateReaders still stands.

## Offline composition

Run `python3 -I -B -S Research/SharedCheckpoint/test_peer.py` at the repository root. Seven tests cover input and output hashes, compilation conditions, source ordering, scope and lease checks, separate setup, budget arithmetic, boundary admission and completion. They do not invoke a Swift compiler, native code or model. Runtime behavior remains unverified.

Use the unchanged public tree as the source. Apply this Swift composition independently of the native overlay. The generator reads the pinned SeparateReaders driver, templates, public evidence and stock Swift and native sources. It checks the earlier generated input byte for byte. There is no output writer.

```python
from pathlib import Path
import runpy
api = runpy.run_path("Research/SharedCheckpoint/stage.py")
files = api["stage"](api["inputs"](Path.cwd()))
```

| Generated serial input | SHA-256 |
|---|---|
| PromptReader.swift, including ActiveAudit | f738c4541ef9e78a4dba8d19876746b4e1e3c409d799bf40bf9986de794b8076 |
| ProjectReader.swift, including worker entry | a7aba2b279de2030a548db55838304d2f15325248bc39c5dd11975f2bdae00b2 |

A separately authorized isolated serial target would replace both corresponding inputs and omit Probe.swift. Keep the existing Swift 5 serial module and package settings. Both OS_PROJECT_PROBE and OS_SHARED_CHECKPOINT are required. Combined, dynamic and live profiles are excluded. The isolated OscillaEngine module must expose the two native declarations below and link their independently verified implementation.

```c
OscModel *osc_project_peer(const OscModel *parent, const char *kernels);
bool osc_project_peer_verified(const OscModel *parent, const OscModel *child);
```

## Ownership and timing

The registry must identify Orchard baseline and B and a Willow private chat before any fixture content is read. The parent is the prepared, idle donor holder. A single-use permit can be made only in the generated worker file. The host holds its lane through native attachment and preparation. Both real lease identities, model bindings, directory, shard identities and owner scopes are checked. No lock crosses an await. Only the trusted serial worker owns the two readers during asynchronous provisioning. An independent tokenizer load, MLX model creation, YaRN setup and model preparation use the peer's own handle. No aliasing of tokenizer caches or allocator storage is assumed safe by this source check. The native proof must reject any shared mutable workspace.

The child has no donor view, branch, grant or lookup. At B's first eligible boundary after 250 ms, the worker verifies peer identity, performs admission under Willow with the paused B tail and held donor charged, and checks leases again before reading the ticket. It repeats the proof after generation and reset. Local checks cover natural stop, first visible callback interval, active geometry and each reader's audited digest. The independent scorer must still verify both answers, all IDs and active digests against registered controls. A thrown error can prevent the final worker message. Preserve incomplete attempts and their status.

Guest setup includes a separate checkpoint fingerprint and occurs between the donor audit and B arrival. Charge guest.ready_ns minus guest.setup_ns separately in whole-request comparisons. Report selection through authorization, stop, completion, retirement, setup and donor audit independently. Retirement marks reset before final synchronization and revocation. The worker adds guest.peer_verified and guest.mapped_and_reserved_bytes. Slots 0–3 keep fresh, automatic, automatic, fresh order. Slot 7 is a separate cancellation check. These inputs cannot replace slots 4–6 or an existing registration.

## Conditional accounting

| Bytes | Fresh | Automatic |
|---|---:|---:|
| Verified identical mapped spans | 8,307,916,800 | 8,307,916,800 |
| Held donor | 283,115,520 | 283,115,520 |
| Paused B allocation | 401,080,320 | 117,964,800 |
| Protected reserve, including the 23,592,960-byte chat | 117,964,800 | 117,964,800 |
| Mapped plus reserved | 9,110,077,440 | 8,826,961,920 |

These totals exclude scratch, retained command buffers, MLX wrapping and possible copies, allocator slack, metadata, tokenizer and temporary peaks. A second MLX view can still raise allocator or driver counters. Do not subtract aliases from observed peaks. Require independent native verification and the original external process guards including measured startup through exit, exclusive 12 GiB ceiling, no swap, power, load, cancellation and closure. The original controller and its pins do not authorize this overlay.

## Native boundary and evidence

The [native overlay](native.py) hosts a single immutable checkpoint in the serial engine, keeps its read-only mappings alive while either handle exists and adds a one-use peer operation. The initial platform entry point still calls makeMetal. A second session is created through the existing backend interface. Its constructor creates a separate queue and command ring. Its verifier checks disjoint address ranges for all 24 scratch buffers and the YaRN table when present. The Swift worker checks setup, both prepared handles, file identities, live leases and owner-specific record bindings independently. Only the two weight buffers can be reused. No runtime backend is added to the standard core.

The native issuer refuses a second peer even after a failed backend construction. The CPU-only [substitute backend](HostTest.cpp) exercises real staged Engine.cpp with two 64-byte fixture files. Check both destruction orders, repeated issuance, missing preparation, wrong program or parent, recursion, missing backend, aliased scratch and an exception. The substitute cannot verify actual Metal or MLX allocation behavior. A shared native mapping does not establish that MLX counts a second set of views only once. Keep the external memory gate unchanged.

The worker binds each of the three fixture reads to a verified scope and checkpoint. It records authorization and entry into each read. No slot other than 0, 1, 2, 3 or 7 can reach this entry. No terminal can establish private separation on its own. Require independent evidence of native and MLX isolation before scoring. Use [the paired reviewer](../PeerReview/README.md) for the independent lease, answer, cache, clock and accounting checks.

Run `python3 -I -B -S -m unittest discover -s Research/SharedCheckpoint` from the root for 11 composition checks. The native generator returns four replacement sources and does not write them. Apply those to isolated copies of the serial inputs with `-DOS_SHARED_CHECKPOINT` on C++ and Objective-C++ inputs and the Clang importer. Keep the serial Release dependency identity and private outputs. The CPU substitute links only with the staged Engine translation unit. Never link it with the real backend.

## Decision on a model run

**Reject the duplicate MLX views for live use.** The pinned MLX Metal allocator adds the length of each successful `make_buffer` call to its active byte counter and updates the peak. It has no address-based discount. The serial loader constructs two raw arrays per reader. With both sets live, two full wrappers would charge 16,615,833,600 bytes before scratch and KV. This exceeds 12 GiB. That is an accounting prediction. It is not a measured physical peak. The tested allocator source is `Source/Cmlx/mlx/mlx/backend/metal/allocator.cpp` in mlx-swift, SHA-256 `b317edbeda67afbafe63a4abe685c810b1fb0fd7d94f5f5ee17a7773bf97c65f`.

Keep the one-shot native peer mechanism for further isolated testing. The next design should construct the two immutable MLX weight arrays once, verify their addresses and ownership and form independent model views. Sample the allocator before and after provisioning while both handles live. Refuse before accessing the private ticket on any missing proof or limit breach. Never reset or subtract from measured peaks.

## Real compile and CPU fixture

The initial request ended in the preliminary GPU load screen, before supervisor invocation. No exact percentage was saved for that refusal. A new request followed a separately reviewed interval with unchanged swap counters. Its four admission windows under the original M5 Pro supervisor recorded CPU idle pairs 97/93, 92/97, 96/96 and 94/97 percent, with GPU utilization 8, 0, 0 and 9 percent. Power remained external. The 42 guard readings show no swap-in or swap-out delta.

The six native objects compiled, the independent C++ host linked and ran against the two synthetic files, and the disabled Swift reader linked with 20 registered Release objects. Each of the nine commands exited zero. Independent supervisor and outer statuses were both zero. The linker ignored one duplicate Swift runtime search path. No model or GPU work ran as part of this compile check. The working checkout and standard launcher were not used as output directories.

| Isolated output | SHA-256 |
|---|---|
| Engine.cpp object | `6d518adb84ad3336eaeb3904ea1c81ee8eb213c0c4e6953a4a3e3a67b4c63e34` |
| MetalBackend.mm object | `39780a9a8c2c63fafcf2055265ce5b37478aced05ea6db219552ae86f2d8bc90` |
| C++ substitute host | `60336a9f037dfdaf1febddf6f189f1c94a9801785b3b4c990d250891363015a0` |
| Linked Swift study | `611eb66eb4834c6cbc83f1d910f63fc67f18cfa8d01757a5ddb580add3b9b945` |

These identify local artifacts. Absolute build locations and toolchain details may change link results. No process peak, live project isolation, GPU equivalence or latency measurement was made here. The linked study remains excluded from model runs.
