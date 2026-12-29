# Retaining one private chat through creator cancellation

**Finding.** A materialized Swift array and a retained native allocator owner can keep a particular MLX descriptor and its data alive. A Swift snapshot alone cannot establish byte immutability or final device release. This guarded C++ helper adds a fixed inventory of the 240 private planes to the pinned [CreatorOwner](../ProjectCreatorOwner/README.md) path. It never grants admission, supplies a private release receipt or reduces a memory charge.

## Reproduce on a CPU

From the review root with Python 3 and a C++17 compiler, run

```sh
python3 -I -B -S Research/ProjectTensorCustody/check.py --sources
python3 -I -B -S Research/ProjectTensorCustody/check.py
```

Use `--engine /absolute/path/to/Sources/OscillaEngine` if the two budget sources reside elsewhere. The first command renders and hashes the inputs in memory. The second temporarily compiles the portable fixtures in this directory, checks the opt-in guard and removes the temporary files. It compiles the actual holder, previous history and budget gates, rollback, registry and prefix bridge with a substitute MLX header and one-page public mapping fixture. The typed CPU substitute creates 240 separately owned, aligned buffers for one chat at a time. It simulates the callback sequence. No checkout of MLX, Apple SDK, model, prompts or device is needed.

An optional **source-only** check for a reviewer with both original checkouts is

```sh
python3 -I -B -S Research/ProjectTensorCustody/check.py --sources --inspect \
  ../project-interactive-check/Apps/BaselineBench/.build/xcode/SourcePackages/checkouts/mlx-swift/Source \
  ../project-combined
```

| Inventory | SHA-256 |
| --- | --- |
| Frozen parent portable inputs | `344a5fc2140b11566b9858a0b27ddd286752ae993c75c3514c6b15349b723fde` |
| TensorCustody.h and .cpp | `582ce1cc6da88301e20141a4bcfe102151cdb551dcfd15c2ea9cbb8173bd4f5d` |
| Full portable fixture | `ad49e4418dc5837d0930e611ab1ac44b2b7fdb523169fc514a5b34f8be9e9f20` |
| Optional 16 reviewed Swift, C and C++ source files | `ffe823dc808dc6c326bdb8993dc9dde278c09acf70a693ca9718a90edcf79610` |

## Observations and limits

The CPU test passed 10,516 assertions. Four guarded runs covered both public finalizer orders with G64 and K32/V64. Sixty adversarial cases quarantined the operation. These include cancellation before seal, revocation, an extra page on one plane, a duplicate or missing wrapper, failed creation or return, a new owner at the identical data address, changed storage before reconciliation or detach, and a wrong late callback. A final wrapper outlived the synthetic actor and returned without calling it. Two separate negative controls constrain any claim of release or privacy.

* A deliberately writable alias changed an active byte in each layout. All identity checks still passed. An independent byte comparison caught both changes, invalidated the holder and stopped reconciliation. Real integration requires exclusive mutation authority and a separate active-state audit against the committed branch.
* In every successful sequence an independent owner held actual CPU storage after the final observed native data owner was dropped. Even after that last test allocation was freed, 512 rows remained charged. This deliberately models an unobserved owner. No inference about actual GPU residency follows.

The public prefix has its own lifetime and proof. The fixture's synthetic authority acknowledges the creator's independent obligations only for testing. Its successful public transition cannot release the private chat. Test inputs represent a 32K creator with 30,720 allocated public rows, a 2,560-row creator tail and a 160-token private ticket in slot 2 with limit 64. Seven predictions leave 166 active rows. The 512-row private debit is 23,592,960 bytes at G64 and 24,903,680 bytes at K32/V64. Neither physical peak nor a scratch bound is measured here.

## Source basis

* In the reviewed `OscillaSessionKit/ProjectReader.swift` lines 186–205 and 737–774, the reader evaluates the planes, makes no-copy byte views, passes their addresses through the native call and saves the branch. `MLX/MLXArray+Bytes.swift` lines 248–252 gives the no-copy Data wrapper no deallocator. Escaping a pointer obtained in `withUnsafeBytes` cannot by itself establish permanent ownership.
* In `MLX/Transforms+Eval.swift` lines 214–220, `materialize` evaluates the inputs and creates separate sealed Swift handles. `MaterializedArray.swift` lines 67–75 blocks Swift updates. `mlx-c/mlx/c/array.cpp` line 46 and `private/array.h` copy the C++ array descriptor reference. In `mlx/mlx/array.h` lines 79, 227, 284 and 347–353, array identity, donation and the data control block are distinct. Holding a descriptor copy and an independent strong reference to its original Data prevents ordinary unique-owner donation. Raw writes or mutations through another privileged path remain possible.
* `Metal/MetalBackend.mm` lines 89–96 and 250–282 use no-copy wrappers with a nil deallocator. Waiting for queued work and clearing the vector supplies no final wrapper notification. `mlx/mlx/backend/metal/allocator.cpp` lines 183–205 can recycle released buffers. The common buffer cache at `backend/common/buffer_cache.h` lines 30–38 can reuse a larger allocation below the smaller of twice the request and the request plus two pages. With 16 KiB pages, 278,528 bytes can satisfy a 262,144-byte codes plane. This is a possible allocator result, not a measured event. The helper rejects any extent unequal to the exact authorized private plane. A post-allocation rejection cannot protect a pre-allocation peak. A trusted allocator bound or conservative separate allowance remains necessary.

## Required host integration

This is an isolated source contract under `OS_PROJECT_TENSOR_CUSTODY=1` and both parent guards. No reader or backend includes it. Nothing here verifies MLX ABI compatibility, compiles the Apple path or authorizes a live run.

1. On one trusted serial actor use one Hold for exactly the admitted nested child. Keep the bridge, History, grants, owner and generation alive. After evaluation and before writing, pass only live, trusted `mlx_array` handles via Swift `ctx` under extended lifetime. Derive native ranges from the retained MLX backing. Validate against actual decoder ranges in their valid lifetime. Use no escaped Foundation pointer as an authority. Reject lazy, non-owned, offset, mismatched, overlapping or oversized buffers. The only reviewed CPU-accessible device layout is shared Metal storage with 16 KiB alignment. Do not apply this raw pointer contract to private or staging storage.
2. At the **private** wrapping site only, call `borrow` for that exact plane and span. Each no-copy Metal deallocator must capture only the returned strong Wrapper, invoke `returned(pointer,length)` once and drop its reference. The serial caller must immediately report `wrapped(buffer != nil)`. Any constructor failure, missing callback or ambiguous order stops progress. No callback acquires an actor, reads credentials or reconciles the ledger. Keep a serial owner alive through all late callbacks, even after failure. The orphan CPU test establishes callback independence only.
3. Require native success, no active callback, synchronized drain, exclusive end of writes and current grants. Only then call `MLX.materialize(tensors)` outside a transform. Store those sealed handles in the actual committed branch, retire writable aliases and pass the resulting handles to `seal`. `nativeFinished` is an input from a trusted call site. The helper cannot independently observe a GPU fence. Never read an arbitrary caller-supplied native handle.
4. Supply the current branch's handles to `present` before prepare, after publication, on creator cancellation and throughout progress, acknowledgment, settlement and explicit detach. The host must enforce the existing `History` checks at every transition and the final `permitsDetach` check inside its synchronous authority. Compare all private IDs and active bytes or their trusted digest independently. On any mismatch call `invalidate`, stop the bridge, retain outstanding charges and quarantine for trusted cleanup. Never retry the failed transition.
5. After successful `detach` remove the host's slot and presented aliases. Poll on the serial lane only. `MetalPending` waits for every registered deallocator and wrapper destruction. `ViewsPending` waits for observed shared owner references. `ArraysPending` drops the holder's descriptors while retaining the Data owners and waits for other observed Data owners. Counts are delay signals only. `LocalDrop` means this observer dropped its own remaining strong references. Unobserved aliases, caches and pending allocator work need independent evidence. The private ledger stays blocked throughout, including after `LocalDrop`.
