# Are there enough repeated activation rows?

This diagnostic counts **distinct eight-word samples**, never reusable rows. It runs one previously seen AC-02 dictionary per length. It leaves all projections, attention, cache writes, output generation and scoring in place. Each observation forces GPU evaluation, so even the ordinary CLI clocks from these processes cannot support a timing claim.

## Reproduce the checks

From the research or Review root use Python 3 only.

~~~sh
R=Research/ProjectActivationCounts
python3 -I -B -S "$R/test_counts.py" -v
# Optional private inputs, read and transform in memory only
python3 -I -B -S "$R/test_counts.py" --pbench "$PBENCH" -v
~~~

Offline dependencies are [ProjectFreshElision/elision.py](../ProjectFreshElision/elision.py), the AC-02 current and original audit records for each length and both tail studies' verified.json and dictionary GPU metal JSON files. The public tests omit one private input comparison. The private test reads only the parent source, build, module, dependency and resource files.

## Private staging under the host's single queue

PBENCH is the original M5 pbench. S must be a new private path outside PBENCH with an existing parent. Run these commands under the exclusive host lock. The two environment flags only mark a launch already protected by that lock.

~~~sh
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1
python3 -I -B -S "$R/stage.py" "$PBENCH" "$S"
bash "$S/buildm5count8diag.sh" "$PBENCH"
bash "$S/buildm5count32diag.sh" "$PBENCH"
python3 -I -B -S "$R/stage.py" "$PBENCH" "$S" --check
~~~

The stage manifest must hash to 6e857dc010e6647c9502d54ec9e440bc60a930d43bf1fbdcfb77e6efd157fdb4. The 105 parent inputs hash to 03b9634e0c5f1e4e06e60f8a819c91e92d3769123d612bae73f14b7459c5d746 as a compact sorted JSON map with one LF. They include the 19 Swift source files from sourcem5extendeddiag and sourcem5attnldiag, two build scripts, unmodified command source, 22 Release objects, 18 modules, 36 headers and seven bundle files. All compiler inputs are copies inside S. Each new executable has its own module cache and copied resources. No dependency in the original tree is relinked. Keep generated sources, modules and the entire build slot private.

The supervisor owns registration, the single launch per length, machine, AC, sampler, power and model checks, and the postflight comparison of the full build receipt. It must bind the executable recorded for each length. Use the original AC-02 idle and low_run flow with audit-core-8192 and audit-core-32704, substituting only the build directories and measured binary hashes. The child executable names are m5count8diag/oscilla and m5count32diag/oscilla under S. Its exact arguments are probe IDS --max-tokens 64 --kv-bits 4. The prompt and controls are fixed to the original audit-current records. No alternate tasks or runtime switches are allowed.

| Length | Dispatch settings retained | Inputs sampled |
|---|---|---:|
| 8,192 | OS_M5_EXTENDED=naxlocal64,naxlocal64,naxlocal64,nax64,naxlocal64,naxlocal64,naxlocal64 | 624 |
| 32,704 | OS_M5_UNIFIED=resident-fused and OS_M5_UNIFIED_STRICT=1 | 2,496 |

## Sampling contract

At each of 39 full layers and each chunk, the committed implementation supplies four actual BF16 inputs. Stage 1 is the shared input to QKV, 5 is the attention output entering O, 7 is post-normalization entering gate/up, and 9 is activation entering down. On the long path stage 7 taps the input to the fused gate/up implementation. No unfused substitute is needed. The held-out position, final cache-only layer and decoder are excluded from counts.

View the input as unsigned 16-bit words and gather eight columns on the GPU along the last axis. The zero-based columns are 1 + j × (K/8) for j from 0 through 7. K is 17,408 at stage 9 and 5,120 elsewhere. Only the gathered words reach the CPU for counting, at most 32 KiB per site and 20,444,736 / 81,626,688 bytes cumulatively. Swift Set resolves collisions using all eight words. The sample rejects nonfinite sampled BF16 values and inconsistent samples on repeated IDs entering first-layer QKV in one chunk. Only counts persist. A varying word outside the sample can leave two unequal rows with the same tag.

The diagnostic keeps normal CLI stdout in the private supervisor. Stderr must contain exactly three LF-terminated lines in order. The original dispatch marker is followed by the active-prompt state marker and then ACTIVATION_COUNTS, one space and compact JSON [n,[[chunk,layer,stage,live_rows,distinct],…]]. No tags, vectors or prompt IDs may be published. The state digest covers the active prompt before decoding. Verify all 64 predictions, including after the first ordinary stop. The archived 32K answer still scored zero of eight positions. Reproducing it is evidence of control parity alone.

## Replay API

* stage.check(root, out) rederives the source and build receipt. stage.validate(receipt) checks its offline structure and static pins. A receipt alone cannot attest the binary's origin.
* verify.parse(stderr_bytes, n) checks framing, marker, active digest, coverage and counter bounds. verify.verify(n, row, counts) checks the exact low_run row schema, frozen score, original 64 IDs, cache size and digest and dispatch. The parent supervisor checks changing clocks, readiness, memory and binary identity.
* For a private postflight cross-check, run the following with the corresponding n.

~~~sh
python3 -I -B -S "$R/verify.py" 8192 "$REPORT_JSON" "$STDERR"
~~~

Use upper_pct["64"] for the optimistic rejection test. It credits every possible skipped 64-row tile at the old profiled rate, with free validation, gathers, scatter and dispatch. The 256-row sensitivity assumes every site keeps complete four-tile stripes. The earlier timing model includes standalone 8K activation in the gate/up budget and counts fused 32K activation once. Below 3% ends this length for the tested within-chunk projection approach on this input. Higher coverage is inconclusive. Actual sharing would require full word equality and separate performance and correctness trials. Neither outcome authorizes reuse or generalizes to unseen prompts.
