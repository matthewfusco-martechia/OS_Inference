# One sealed MLX root per checkpoint shard

**Decision.** The isolated worker compiled. Keep it disabled pending independent review of the native peer and a separately registered setup measurement. No measured memory reduction or dispatch authorization follows from it.

The two-reader baseline calls NativeHandle.promptModel twice. Each call creates a managed MLXArray wrapper for each native shard. The inspected Metal allocator constructs a buffer for each successful make_buffer call, increments active memory by its full length and updates the peak. Two simultaneous successful wraps of the same 8,307,916,800 bytes therefore charge 16,615,833,600 bytes to that allocator before scratch. This exceeds the 12 GiB gate even when the physical mappings coincide. If wrapping fails, the array constructor may allocate and copy. This experiment rejects an address change. That check cannot prevent a transient allocation before detection.

## Pinned source review

[dependencies.json](dependencies.json) gives repository URLs, full commit IDs, paths, line references and SHA-256 values for all fourteen inspected public files. The package lock is also pinned by the generator. The inspected sources are from mlx-swift at `7ede4fd6d05f63305c1c0ebf4f8c1909a637c574`, its mlx submodule at `36969c094354086e15d2a327a9c50feb20b9cf11`, its mlx-c submodule at `a26f2d584a14ec619ae8db9a09be03becd47598a` and mlx-swift-lm at `f7184693987515412daf57f0fc2f4e2066a57524`.

* The managed constructor transfers cleanup to a finalizer. Each of two raw roots captures only the original NativeHandle. Neither handle holds the root store or a ProjectReader. The finalizer keeps the owner alive through release without a cycle.
* MLX materialize evaluates and copies the array context via mlx_array_set. MaterializedArray is a sealed MLXArray subclass. Ordinary slice operations still return new array handles. The external buffer has a custom deleter and is excluded by the inspected donation check. Keep the native read-only mapping and the two originals alive. No unsafe mutable accessor, transform or in-place operation is applied to the sealed roots.
* The original Qwen3 preparation filters keys for tied embeddings. Quantization replaces modules on the newly created model. Module.update calls _updateInternal on the destination parameter, leaving the input unchanged. The pinned loader's tensor slicing, dtype conversion, reshape, quantization, parameter update and preparation are retained. Both readers have their own model, parameter handles, tokenizer initialization, YaRN setup, branches and native workspace. No assumption about independent tokenizer internals or allocator sanitization is made.
* Only the isolated ProjectReader path changes. The original PromptReader method remains available unchanged to its own callers. The root owner validates the lease and shard identity before wrapping. Borrowing requires both active lease bindings, authorization of the held donor, distinct native handles, the native workspace and mapping proof and matching file identities. It repeats the checks under the parent lane. There is no lock held across an await.
* Each reader verifies raw root count, shape, disjoint virtual spans and actual backing pointers. After model evaluation it checks every loaded checkpoint parameter against the native offset, expected shape and dtype and requires distinct parameter objects across readers. Equal values alone cannot pass. The checks do not prove physical disjointness of unrelated allocations. Unknown transformations or extra copies can cause refusal. Source review cannot prove that linked binaries match these sources.

## Reproduction and integration

Run `python3 -I -B -S Research/SharedWeightRoots/test_roots.py` from the repository root. Seven tests cover source composition, drift, ownership, address checks, independent setup, the original loader and observation order. The optional `check_dependencies(checkouts)` takes the local SourcePackages/checkouts directory and rehashes the fourteen files. It does not fetch anything. All fourteen matched the recorded hashes during this review.

```python
from pathlib import Path
import runpy
api = runpy.run_path("Research/SharedWeightRoots/stage.py")
files = api["stage"](api["inputs"](Path.cwd()))
```

Use the same isolated native peer overlay and serial Swift input roles as SharedCheckpoint. Require OS_SHARED_WEIGHT_ROOTS in Swift in addition to OS_PROJECT_PROBE and OS_SHARED_CHECKPOINT. The unchanged generated PromptReader.swift has SHA-256 `f738c4541ef9e78a4dba8d19876746b4e1e3c409d799bf40bf9986de794b8076`. ProjectReader.swift with the worker entry has SHA-256 `ce22a8c04cd4f74e0aeea3434f6e1524d17bd7d90b2d4b1066ab400ec1f480f6`. Do not duplicate ActiveAudit or the previous entry point.

## Separate observation protocol

See [PeerFrames](../PeerFrames/README.md) for the offline replay of these messages. The old controller cannot authorize these frames. A new independent supervisor would have to authenticate this composition and preserve the complete original load, supply, swap, coverage, deadline, cancellation and closure gates. Never dispatch using the earlier reader registration.

| Worker frame in order | Required single-byte acknowledgment |
|---|---|
| Original ready | G |
| weights_phase before, index, memory | P |
| weights_phase after, index, memory | W |
| Original result with weight_setup.before and weight_setup.after | A |

Preserve each frame before deciding. Verify physical samples and all original guards at both new barriers. Withhold the acknowledgment and retain the failure when a measurement is missing or vetoed. The worker independently refuses an invalid or excessive observation even on acknowledgment and checks again before ticket access. A setup-only diagnostic should end at the after barrier under its own explicit closure plan. It cannot count as a completed service trial.

Both observations use the existing task footprint, resident and MLX current and peak counters, with no peak reset. The first follows donor preparation and precedes peer provisioning. The second has both readers alive before B arrival. Check that both frames match their final copies. Preserve the time spent awaiting acknowledgment separately from guest setup. Do not subtract the wait from whole-process cost. Compare MLX active and high-water changes with independently sampled process memory and unchanged stop, quality and state controls. No alias deduction from observed peaks is permitted. Absolute peak checks remain mandatory. Neither these observations nor the one-wrap design establish that the entire request will fit.

## Isolated build result

The first shared-root compile on an AC-powered M5 Pro succeeded. The six native object files matched the earlier peer build byte for byte. The Swift compilation used the same target and Release flags, the two reviewed generated inputs above, and the extra Swift define `OS_SHARED_WEIGHT_ROOTS`. Only the private staging, module cache and output paths differed otherwise. The standalone executable was never opened for execution. The process, wrapper and independent build review each exited zero. The linker ignored one duplicate Swift library search path. Both system swap counters stayed fixed over ten guard observations. CPU idle was 91–99% across the four locked pairs and observed GPU use was 0%.

| Evidence | SHA-256 |
| --- | --- |
| Reviewed private build registration | `b51c8edad03d8e9ff00090b49a869b703d3b01aee343b267699aa39c5ed4fd92` |
| Toolchain identity | `f9b7f1c06f3b440b777efaa160b15bb7b3cf01091eacb93e37551cecc2112dc7` |
| Build journal | `8ff33c570ddb79c10d63de2bb5fcbb6b16733367e887f20da52f36ee17020814` |
| Compiler supervisor receipt | `0027bd308268214c303e785e5bd1912e9c8583507fbdc180dcf3df43acd03fd6` |
| Disabled executable | `5f41ac78e78c8c98a87a3473d67818ed8753dc4c4f443d1535dc06b1352f1b06` |

These digests identify this build. The public generator and tests reproduce the source checks. They do not supply the private launch receipts. No model was loaded. Memory savings, aliasing during inference, prompt speed and correct completion all remain unmeasured. Held for independent admission, exact backing checks and live validation. Keep the ordinary reader and fallback available.
