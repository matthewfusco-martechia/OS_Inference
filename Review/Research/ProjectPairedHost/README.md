# Private two-writer parity probe

This source overlay adds a one-shot controller to [PairedDecode](../ProjectPairedDecode/README.md). It tests the prediction at **ordinal 23** for the existing 8,192-ID G64 agent A and B synthetic project. The reviewed [03](../../docs/prefill/project-cycle/evidence/stop-8192/03.json) and [04](../../docs/prefill/project-cycle/evidence/stop-8192/04.json) stop controls and the independent [combined controls](../../docs/prefill/project-cycle2/evidence/c-smoke-8192-01/data) agree through that ordinal. A and B share the first 21 predictions. A then has 23 → 18 and B has 17 → 22. An exchange of either input or output is observable. The earlier 8 → 9 design could miss such an exchange.

The probe does not finish an answer, install a production actor, qualify an interruption tail, or grant a larger working set. It is a bounded ownership and native correctness challenge. An exclusive supervisor is still required. No native test result is implicit in a source inventory.

## CPU checks

Run from project-cycle2 with Python 3.10 or newer.

~~~sh
H=Research/ProjectPairedHost
python3 -I -B -S "$H/test_host.py" -v
python3 -I -B -S "$H/stage.py" --root .
~~~

The checks render source in memory. They cover all 480 independent plane extents and eight heads with tiny boundary canaries, precise slot seeds and expected results, negative synthetic receipts, stock private preparation and dispatch reuse, build receipt checks, terminal ordering and callback accounting. Python does not execute C++, Swift, ARC or Metal. Use a full source checkout with the published synthetic controls. No model, prompts, Apple SDK or device access is needed for these checks.

| Pinned input or output | SHA-256 |
|---|---|
| PairedDecode parent render | 56ae1bc75badede4575ef5487ce38b0550855a115dfc533cd0cc14ab76653334 |
| stage.py | 713e4404e68f688e91c557c9d83c8e02d39b5ae7eefaeb0e0a6c2e2cac213398 |
| contract.py | 75dba566e7d24e093a38982c1549a661ab1c5ef9ead26abf458c2114da2a4001 |
| Generated source inventory | 2c0b3f5887c7d299d81ca91a7d003da88f255ffa10340b349eb9284d612d0e59 |
| stage.json including final LF | 9b6c8f1fcf08752cead6ba46c8b6af9e66669562cd7307e654f106f55d3a8f0c |

## Private integration

Use one unused private output folder under .build and the previously verified Release objects. No package resolution, public app or ordinary CLI change is needed. The external operator controls hardware, memory, AC and lock preflight and every build or run.

~~~sh
H=Research/ProjectPairedHost
XCODE="$PWD/../project-interactive-check/Apps/BaselineBench/.build/xcode"
OUT="$PWD/.build/second/paired-engine-01"
python3 -I -B -S "$H/stage.py" --root . --out "$OUT"
bash "$LOCK" bash "$OUT/scripts/project/build.sh" "$XCODE" paired serial
python3 -I -B -S "$H/stage.py" --root . --out "$OUT" --check --xcode "$XCODE"
P="$OUT/.build/project/paired/project-probe"
~~~

The build argument serial selects the existing serial host compilation recipe. Both test arms use the **same** binary. Regenerate and compare source with stage.py check(root,out). Its build_receipt(root,out,xcode) also rechecks the executable, seven isolated native objects and twenty linked Release objects. The generated builder checks staged sources and Release object hashes before and after compilation. Pin stage.json, build-inputs.json, all external inputs and the binary independently before the trial. The portable validate_build(doc,stage) checks structure and binding only. It cannot establish trusted compiler execution or reconstruct the executable.

Each child gets argv starting with the private probe path, existing frozen fixture directory F, 8192 and one registered suffix from commands(). For instance, the first suffix is paired pair-8192-00 serial ab normal. Require OS_PAIRED_HOST, OS_CORE_QUEUE, OS_LOCAL_M5_QUEUE, OS_REQUIRE_POWER and OS_PROJECT_COMBINED_ACK each equal to 1. Supply the registered OSCILLA_MODEL_DIR and ordinary offline environment. The production-style CheckpointLease authenticates the ten-file model fingerprint before reader initialization, revalidates descriptors and requires the two original mapped shards. Only the registered orchard manifest and the exact original agent_a and agent_b files are read. There is no archive or key service. No scope or general-purpose prompt may be chosen by the child.

| Runs | Arm | Native action | Expected outcome |
|---|---|---|---|
| 00, 01 | serial | Two ordinary depth-one submit and wait pairs | Both accepted |
| 02, 03 | pair | Two ordered encoders in one command | Both accepted |
| 04, 05 | pair veto | Cancel A before commit of a fully encoded command | No commit or additional callback for either |
| 06, 07 | pair cancel | Mark A cancelled immediately after commit and drain both | Accept only B |
| 08, 09 | pair revoke | Revoke B after accepting A, before accepting B | Accept only A |

Even indices encode A before B, odd indices B before A. Original controls and independent preparations always run A then B. Delivery always uses slot order after all submitted commands drain and all expected view callbacks retire. These are deterministic local challenges. They do not demonstrate cancellation arriving on an independent thread. No real foreground chat is submitted.

## Custody and accounting

* The real reader commits both old 22-prediction controls, then takes its ordinary exclusive lock. Two fresh candidate tails run the unchanged private preparation, logits and native generation body with the exact 22-prediction limit. Stopping via a callback on a longer request could already have written an extra speculative KV row. Both independently prepared 8,213-row digests must match their old controls and differ across agents.
* The native controller consumes one process-local attempt. Each independent candidate's 2,069 active private rows are copied while the Swift Data borrow is valid into 240 separately owned anonymous mappings. Unused bytes get slot-specific canaries. No mutable MLX backing or raw pointer from this transfer escapes the borrow. The old controls, prepared arrays, immutable public mapping and checkpoint remain held during the transaction. The original reader's earlier no-copy decoding dependencies are unchanged.
* Both lanes use the same checkpoint, pipelines and read-only 6,144-row mapping. They have separate feedback rings, physical writable planes, scratch and result cells. The paired path uses one command and two encoders on one queue. The serial path uses the original single-lane submission and wait for each. Neither claim implies parallel execution.
* The custody record binds the actual 720 wrapper addresses and lengths. Each callback token must retire exactly once, including last-reference disappearance, before the controller can deliver results. A failed or undrained command, uncertain view release, or a five-second retirement timeout terminates the one-shot process without returning unsafe views. Earlier steps and failures remain part of the study.
* For the one prediction only the single new physical row in each submitted lane may change. The actor checks all old active bytes and remaining padding, rehashes both old and independently prepared branches, then computes the active digest of each accepted 8,214-row shadow before requiring all 480 unmaps. A denied slot reports its untouched 8,213-row state. Its tentative newly written row cannot be accepted, published or reused. No history is installed by the replacement step. The reader and original grants remain retained through the final ACK.

| Byte debit | Bytes | MiB |
|---|---:|---:|
| One common prefix and both committed branches | 519,045,120 | 495 |
| Two independently evaluated replacement tails | 235,929,600 | 225 |
| Two private writable native copies | 235,929,600 | 225 |
| Full future chat reserve | 117,964,800 | 112.5 |
| Required KV | 1,108,869,120 | 1,057.5 |
| Additional two-lane page-rounded scratch, outside KV | 23,101,440 | 22.03125 |

The actual osc_project_budget checks use OSC_KV_RUN at each increment and include all in-flight tails. The copies make this more conservative than the 832.5 MiB proposal. The 2,560 MiB ceiling stays unchanged. An extra 16 KiB for each private MLX plane across four banks and the future reserve would raise that scenario to 1,076.25 MiB. The native copies are exactly page aligned. Retiring bytes are zero **on entry** to a new isolated process. Credited bytes remain zero for the entire decision, including after explicit unmaps. Metadata, outstanding command resources, the stock backend, model, MLX cache, prefill working set and copies of prompt descriptors remain separate from the KV bill. The experiment does not establish a total process bound. Require independent sampling, process lifetime watermarks below 12 GiB, the original power and swap guards, and no dispatch authority for ordinary use.

## Receipt and rejection

See [contract.py](contract.py) for commands() and the synthetic mock(i) object. One compact record precedes the ASCII ready line. The operator must sample while held, then return ASCII x within five seconds and require successful exit. Failure, EOF or any unexpected extra record invalidates the attempt.

All absolute clocks ending in _ns share the host uptime domain. start_ns precedes input verification. ready_ns follows reader initialization. control_ns covers 22 callbacks per prior history. callback_ns first contains the 22 newly prepared callbacks and then only a successful additional delivery. begin_ns follows transfer of both charged copies. commit_ns records each actual precommit edge and drain_ns each completed wait. end_ns follows audits, unmaps and the final lifetime watermark inspection, before serialization and the ACK hold. Include all setup and control work in whole-process cost. There is no speed comparison from these diagnostic clocks.

Ten complete children should account for 440 control callbacks, 452 candidate callbacks, ten commits and ten drains. The revoked_mask field identifies any denied slot, including an explicit cancellation. Unexpected receiver refusal poisons the command. Require exact control, prepared, held and active hashes for the same slot and ordinal across all relevant arms and orders. Reject mismatched state, an extra result, early delivery, incomplete shutdown, unauthorized retry, resource or power failure, or changed registration. Preserve the first discrepancy without rerunning it into a success.
