# A separate charge for checkpoint metadata during cold open

**One reviewed loader requests at most 200,000,000 bytes of safetensors header copies.** With the two existing 2 MiB metadata limits and a second Swift config read, the conservative sum of all five input lengths is **206,291,456 bytes**. It is separate from the 8,307,916,800 bytes of model mappings. The two real header lengths are absent from the public record. The host hook below can recover their sum during ordinary authentication without reading another byte from a shard.

This bounds explicitly requested **input payload**. Foundation may share backing or allocate additional internal objects. There is no bound here on allocator rounding, parsed JSON, resident memory or the process. Keep the existing reader and fallback. No dispatch grant is issued.

## Replay

From the checkout root, with stock Python 3.10 or later, run

```sh
python3 -I -B -S Research/ProjectLoadBound/load.py
python3 -I -B -S Research/ProjectLoadBound/test_load.py -v
```

Both commands use public sources, the [AC-02 plan](../../docs/prefill/project-cycle2/evidence/ac-02/data/records/plan.json) and the [RouteBudget proof](../ProjectRouteBudget/result.json). [The dependency list](load.py#L9) pins the source files and both inputs. [RouteBudget](../ProjectRouteBudget/README.md) independently reconstructs the file-length match from three admission receipts. The replay checks the original ordered ten-file fingerprint. Shard lengths transfer between those registrations because the file identities match. The binary, lifetimes and sampled memory do not transfer. The code under review and the archived executables have no proven build equivalence. The [reference report](report.json) leaves the actual header sizes and whole-device bound null.

## Charge the request once

1. [Engine.cpp](../../Sources/OscillaEngine/Engine.cpp#L12) maps the two shards before Metal wraps the same backing. Their exact unrounded sizes are 5,354,381,380 and 2,953,517,136 bytes. The full-mapping policy rounds each to 16 KiB. The [Metal wrappers](../../Sources/OscillaEngine/Metal/MetalBackend.mm#L89) request no-copy access.
2. [Checkpoint.mm](../../Sources/OscillaEngine/Checkpoint.mm#L60) deduplicates shard names and reads one little-endian 64-bit header length per mapping. At lines 85–88 it bounds each length by the smaller of 100,000,000 and file bytes minus eight **before** requesting an NSData copy. Both objects can fall within one autorelease pool. Reserve their sum without assuming the first is already freed. The length words and original JSON bytes are already mapped.
3. The existing [descriptor observer](../ProjectBoundedRoute/route.py#L76) caps config and index bytes at 2 MiB each before a prospective launch. The native file reads occur before their own parser limit, so this smaller allowance requires that separate guard. [PromptReader.swift](../../Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift#L26) reads config again and constructs MLX views from the mapped words before checkpoint preparation, quantization, module update and evaluation. Charge config twice if lifetime separation is unverified. The five-input ceiling excludes tokenizer inputs, decoder objects, temporary initialization of a new model, dequantization and any real materialization of those views. Do not add mapping bytes again for each reference.
4. A whole-device provider would still need authenticated child backing and source identity, allocator, pipeline and temporary workspace limits, host reservations and protection through final drain. A process sample is a veto only. Adding this component to a reading that already contains it would double count.

## Future owner hook

`tapped_data(data)` takes the result data of [BoundedRoute's setup](../ProjectBoundedRoute/route.py#L313) in a trusted host. It returns a private copy of the control bindings and a one-use pair of scan checks. Construct the original observer with the new data and the original prepared job. Wrap its preflight as `receipt, inputs = scan(observer.preflight)` and its postflight as `receipt2, inputs2 = scan(observer.postflight)` in the same retained scope. The charge only accompanies a still-denied receipt. There is no live command here.

The original [registration loop](../../scripts/project/registration.py#L51) still hashes each byte once per scan. For each shard the tap retains only the first eight bytes in addition to a digest and count. No JSON or tensor data is retained or emitted. It requires all 11 original digests including the reference executable, the registered byte lengths and matching pre/postflight receipts. Failed checks terminate the observation. The previous descriptor, symlink, identity and namespace checks must all return successfully. They are outside the payload calculation. The tests execute the exact pinned inspect body with inert handles returning three bytes at a time and rebind it as the original observer does. A changed suffix with the same prefix, an interrupted scan and a changed postflight all fail.

## Why lengths alone do not establish a 115 kB allowance

The [Metal loader](../../Sources/OscillaEngine/Metal/MetalBackend.mm#L97) checks four norm vectors and seven triples of weights, scales and biases per layer. For the **untied** 151,936-vocabulary case, 40 layers plus two vocabulary matrices and the final norm require 1,007 views. The U32 codes and two BF16 coefficients per 64 values take 9/16 byte per matrix element. Including norms gives 8,307,783,680 bytes.

If all those ranges are present, correctly shaped and disjoint per shard, the two header lengths sum to at most 8,307,898,516 − 16 − 8,307,783,680 = **114,820 bytes**. Gaps can only lower that figure. `audit_views` checks native absolute byte offsets and exact required names, shapes and packed flags under that stronger contract. Tied weights or extras fail this narrower rule.

The native [range checks](../../Sources/OscillaEngine/Checkpoint.mm#L89) only test each tensor individually. The virtual regression constructs a fully disjoint layout attaining 114,820 bytes, then a second layout with the same shape inventory and file sizes, two 100 MB headers and overlapping offsets. All individual alignment and extent checks pass before the intersection check rejects the second layout. These are synthetic descriptors with different hypothetical content hashes. Neither establishes the real checkpoint layout.

Even one additional complete packed copy alongside both mappings would require **16,615,700,480** logical bytes. Ignoring every other cost, 24 extra full layer copies of 185,815,552 bytes fit below 12 GiB and a 25th cannot. This is a capacity counterexample for a copy-based design. It does not establish that MLX makes those copies.
