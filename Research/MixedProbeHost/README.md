# Isolated mixed-value probe host

**Disabled.** This folder prepares a separate macOS arm64 reader for [MixedWriteProof](../MixedWriteProof/README.md). There is no model launcher in the builder. The standard engine, MLX fallback and earlier experiments stay unchanged.

## Portable review

From Intelligence, run

~~~sh
D=Research/MixedProbeHost
python3 -I -B -S "$D/test_host.py" -v
python3 -I -B -S "$D/host.py" sources | shasum -a 256
~~~

Expect source SHA-256 `5de6dfd451a20b2acbabf89bf96a40a372bd900d033c0e20e4d8075c7ed6deed`. All receipt hashes include the final LF. The source record covers the host, 12 frozen files from write proof `e23a325d850e170661f3b0c513520042d809bbf7ef1b4bbea801977f5cc2e652`, one generated Swift command, input hashes, package lock, compiler arguments and module map. The tests exercise source composition, refusals, the single-record wire format, a synthetic slot and the historical wrong-answer veto. They need no compiler, tokenizer, actual prompts, model or hardware.

## Coordinator build after approval

Use the relocated Xcode root for the **project-release** K32 and order studies. Only the relative package layout and hashes select this role. The K32-02 plan pins the 20 Release objects and ten checkpoint inputs. The coordinator separately inventoried 77 files, covering those 20 objects, 17 Swift modules, two C headers, 31 Cmlx files and seven files in three resource bundles. That inventory is independent of the historical K32 plan. Require a fresh exact match after relocation. A mismatched object, missing module, absent pin or changed bundle is a hold.

Set `XCODE` to the canonical directory containing `Build/Products/Release` and `SourcePackages/checkouts`. Use a new, private `SLOT` outside the dependency tree. The following commands are for the coordinator. Build only after acquiring the exclusive queue and checking power. The flags are assertions supplied by the supervisor.

~~~sh
set -euo pipefail
D=Research/MixedProbeHost
SRC=5de6dfd451a20b2acbabf89bf96a40a372bd900d033c0e20e4d8075c7ed6deed
INV=f3ca968e2cc2ba4a29bf74b7bbef517c19f3d0f2971be7edc0f065ab4840eaf6
test "$(python3 -I -B -S "$D/host.py" sources | shasum -a 256 | cut -d' ' -f1)" = "$SRC"
test "$(python3 -I -B -S "$D/host.py" inventory --xcode "$XCODE" | shasum -a 256 | cut -d' ' -f1)" = "$INV"
python3 -I -B -S "$D/host.py" build --xcode "$XCODE" --slot "$SLOT" \
  --source-pin "$SRC" --inventory-pin "$INV" | shasum -a 256
~~~

The three required environment assertions are `OS_CORE_QUEUE=1`, `OS_LOCAL_M5_QUEUE=1` and `OS_REQUIRE_POWER=1`. Keep compiler diagnostics private. Record the successful final digest externally as `BUILD`. A failed assembly spends its slot. The builder copies the verified inputs into the isolated slot, compiles the four native units, links the three Swift files against the 20 objects and explicitly links Accelerate, Foundation and Metal. It verifies the isolated inputs and originals again and retains the copied bundles. The checks cover arm64 Mach-O headers, byte hashes and slot membership. The operating system, SDK, compiler and local toolchain remain separately trusted dependencies.

Before and after each authorized process require

~~~sh
python3 -I -B -S "$D/host.py" check --xcode "$XCODE" --slot "$SLOT" \
  --inventory-pin "$INV" --build-pin "$BUILD" | shasum -a 256
~~~

Expect `BUILD` again. Portable replay can call `validate_build(receipt, INV, BUILD)` with the parsed `build.json`. A matching receipt alone cannot establish what ran.

## Private supervisor contract

* Load `host.py` from the reviewed checkout after authenticating its source. The approved model role is exactly `$HOME/Developer/oscilla-models/Qwen3-14B-4bit-128K` under the current account. Keep the directory and fixture physical. In the coordinator's existing checkpoint, nine of the ten registered files are aliases. The supervisor resolves each role only to a distinct account-owned regular file under the same home, rejects group or world writable targets, and requires the exact ten-file set apart from an optional README. This exception applies only to checkpoint entries. Call `verify_inputs(name, fixture, model)` before and after every child to verify the fixture, tokenizer, metadata, index and two shards. Compare the returned inventory across the process and require all eleven digests on each pass. Descriptors stay open through each hash pass and physical pathname recheck. A replacement with the same contents changes the inventory. Keep these opaque bindings private. The command also checks the fixture bytes and eight metadata files before constructing a session. Endpoint checks assume a trusted, quiescent filesystem during execution.
* Retain only the five previously scored case names, in order `baseline`, `held_out_dictionary`, `original`, `sham`, `exchange`. The second name denotes the already measured dictionary in LH-01. Use registered file bytes exactly, including LF where registered. Each input contains 32,704 IDs. Supply no new inputs.
* Launch a fresh private process with argv `[SLOT/mixed-probe, probe, FIXTURE, --kv-bits, 4, --max-tokens, 64]`. Use a minimal clean environment with the three supervisor assertions, account `HOME`, `OSCILLA_MODEL_DIR`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `TOKENIZERS_PARALLELISM=false`, `OS_MIXED_CHECKPOINT` from the verified source manifest and `OS_MIXED_CASE` equal to the registered name. Set `OS_RESEARCH_VALUE` and `OS_TAIL_OBSERVE` in the exact four-arm order `k32/0`, `k32/1`, `k32-vbf4/0`, `k32-vbf4/1`.
* Require exit zero, empty stderr and one private stdout pipe. Drain concurrently with a 65,536-byte total limit including LF. Never echo, export or log child output. Only the supervisor receives the 64 synthetic predictions, state hashes, read counts and write counts. No prompt or decoded text is returned. Use `parse_reply(name, profile, observe, stdout_bytes)` with integer observer 0 or 1. A malformed record fails closed. Preserve the first process or transport failure without raw output.
* Replay the unchanged primary scorer and resource checks. After each record run `V["validate"](name, records_so_far)` with the four-field envelopes for that case. Stop at the first hold. Require all four arms and `write_verified` before moving on. Preserve the original misses. Exact control IDs include the forced suffix. Score only through the first stop. Transport validity carries no answer credit.
* Independent supervision still owns registration, one-use attempts, scheduling, device identity, AC, no swap, sampling, timeout, full allocation accounting and the process peak below 12 GiB. The largest nominal charge including the observer and reserve is 2,473,172,992 bytes. Only CPU tests were exercised here. Native compilation, device execution and exact observed parity remain unverified. No timing, deployment or reserved-evaluation decision follows from this builder.
