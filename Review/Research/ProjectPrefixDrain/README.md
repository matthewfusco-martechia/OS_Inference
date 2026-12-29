# Observing release of a shared prefix

This optional source overlay records the anonymous public prefix allocation used by the reader. The original native destructor ignores the result of munmap. The original MLX view holds the Swift owner until its finalizer. The original Metal prefix wrappers install no deallocator. A branch disappearing or a command completing cannot certify release of all the wrappers.

The enabled overlay changes the lifetime rule. It defers munmap until the original native owner has been destroyed and all tracked no-copy callbacks and their tokens have finished. The measurement describes this stricter path. There is no released-byte credit or automatic gate settlement.

## Reproduce offline

From the review root, use a C11 and C++17 compiler, POSIX anonymous memory and Python 3.

    python3 -I -B -S Research/ProjectPrefixDrain/check.py

The portable test pins the stock ProjectPrefix.cpp, Backend.hpp and public headers in Sources/OscillaEngine. Use `--engine PATH` to specify this directory. It compiles just the prefix translation unit and drain adapter with a metadata stub. The decoder aborts if reached. Both the 46,080-byte and 48,640-byte rows are exercised. The second geometry uses the two K32 plane width edits.

With the pinned combined source sibling and the earlier overlay inputs available, run the stronger source-dependent test and obtain both generated source inventories.

    python3 -I -B -S Research/ProjectPrefixDrain/check.py --combined ../project-combined
    python3 -I -B -S Research/ProjectPrefixDrain/stage.py --combined ../project-combined --layout g64
    python3 -I -B -S Research/ProjectPrefixDrain/stage.py --combined ../project-combined --layout k32

Each test invocation checks both geometries. The sibling version exercises the actual combined prefix source with the resume entry and verifies the callback wiring as source text. The temporary CPU test directory is removed. The first inventory SHA-256 is 3f498626afb6fa3332327092d9d900542ff1fd56340171eeadbe51a3ffcfb7ea and the second is 94caff5994b36153ba511c718125daf83fb02fe07887c61f626cbb192eff99ec.

The tests interpose only on the two allocation calls, verify address and extent, and normally forward to real mmap and munmap. They use real import, protection and destruction. Simulated callbacks cover disposal after owner death, a callback before its constructor returns, 240 concurrent plane returns on two threads, failed wrappers, dropped observers, missing results, duplicate and wrong-extent completions, and a repeated take. Injected failures include allocation and unmap errors. Only the tests manually clean up maps deliberately left unresolved. On the development CPU each geometry checked 579 assertions over 13 mmap attempts, one failing, and 10 munmap attempts, two failing. Two ambiguous wrapper lifetimes withheld unmap. The harness exercises C++ tokens and call order. It does not execute MLX, Swift, a GPU, a model or ARC.

## Compiler and host checks

The two CPU harnesses each passed 579 assertions at 46,080 bytes per row and 579 at 48,640. They exercised delayed callbacks, a missing callback, duplicate observations, allocation and unmap failures. A successful virtual unmap can be claimed only once.

With the pinned combined checkout and Release dependencies, verify the [compiler record](typecheck.json) without linking or starting the engine.

    python3 -I -B -S Research/ProjectPrefixDrain/typecheck.py --combined ../project-combined --xcode "$XCODE" | cmp - Research/ProjectPrefixDrain/typecheck.json

Both layouts passed with the feature disabled and enabled. Each case checks the Swift reader plus the native prefix, release and Objective-C++ Metal host sources. This validates the bridge. The next test must exercise real MLX and Metal wrappers under the single device queue.

## Host contract

1. Load stage.py with runpy and call sources(combined, layout) with the canonical combined checkout path and g64 or k32. It returns relative source names and bytes in memory. pin(files) hashes the sorted compact JSON index of SHA-256 values plus LF. The previous LiveAdmission and combined input checks apply. The ordinary reader remains in the disabled branch. For the isolated opt-in host, include PrefixDrain.h alongside LiveAdmission.h in the engine module, link PrefixDrain.cpp and the existing live gate dependencies, and define OS_PROJECT_PREFIX_DRAIN consistently in Swift and **every** native translation unit. Keep the LiveAdmission Swift switches OS_PROJECT_COMBINED, OS_PROJECT_BACKGROUND_RELEASE and OS_PROJECT_LIVE_ADMISSION enabled, and OS_PROJECT_LIVE disabled. Mixed ProjectKV layouts are incompatible. The opt-in path intentionally rejects unobserved native creation and archive restore.
2. On the trusted serial host implement ProjectPrefixAuthority.observePrefix. Check that the key exactly matches the authorized current create request and the ledger's expected bytes. Create and retain one ProjectPrefixWitness per unique reader, generation, scope, serial and prefix identity. Return that same witness to the reader. Bind each identity once, never create a second witness with a recycled key. The key correlates records and supplies no authorization. The reader rechecks the live ticket after registration and before allocation. A cancelled request before creation can leave a pending witness with started equal to zero. It confers no credit.
3. The constructor verifies the page-rounded allocation against the key before calling mmap. The owner, observer and callback tokens reference one state. MLX retains its original strong owner capture. Metal retains only the independent token. No asynchronous native callback needs the destroyed model, owner, watch or reader. The caller must keep the owner valid throughout every synchronous borrow and must never retain an unmanaged raw plane past the owner. The two counters report opened tokens, live tokens, successful wrappers, qualifying callbacks and failed wrappers. A token stays live until the last enclosing reference disappears, which can be later than callback entry.
4. Retain the observer through a separately authorized logical detach or rollback. Inspect the matching key out of band. Serialize observer destruction with observer calls. The detached field denotes actual native owner destruction. Pending, invalid, failed and already-consumed outcomes cannot establish a fresh release. For an unambiguous success, take(key) must return OSC_PREFIX_RELEASED exactly once. A prior inspect can report RELEASED without consuming it. Verify bytes, generation and identity against the original reservation and separately verify the current ownership transition. A failed witness stays failed even if eventual disposal unmapped its storage. An ambiguous result or absent required callback blocks automatic unmap and may retain the map until process exit. Failed munmap is recorded once with errno and never retried. Dropping a watch cannot trigger early unmap. osc_prefix_losses tracks unclaimed attempts, failures among them and still-unmapped allocations after the last state reference disappears. These are anonymous cumulative diagnostics, unsuitable for settlement.

## Scope of proof

A successful observation concerns exactly one virtual prefix mapping. It proves neither a reduction in resident bytes nor complete retirement of the admission transition. The host still needs evidence for private tails, previous slot allocations, provisional work, paused sessions, scratch, allocator caches, model resources, untracked aliases and any other in-flight reservations. No admission decision, authorization, cancellation, hardware measurement or existing result changes on the strength of this witness alone. The callback bridges still require native integration checks and independent observation on the target runtime.
