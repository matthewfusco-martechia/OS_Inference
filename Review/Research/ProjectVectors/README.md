# Private layer 20 attention capture

This experiment samples one native Qwen3-14B decode step on an Apple M5 Pro.
Four **sequential** synthetic requests use one project reader. Baseline creates
the sealed prefix. Agent A replaces baseline in slot 0, agent B uses slot 1,
and the registered full-length chat prompt uses slot 2. The capture does not
demonstrate four simultaneously live branches or measure inference speed.

## Build from the research worktree

Use a trusted disposable parent directory, an absolute path to the previously
prepared Xcode products tree and a fresh output name. The source worktree
must point at `625f87118665f65e4315b0594b01ecfc8264515f`. Omitting the output
argument only checks the 24 input pins and renders the patches in memory.

    umask 077
    ulimit -c 0
    python3 -I -B -S Research/ProjectVectors/stage.py ../project-main
    OUT="$PRIVATE_TEMP/source"
    python3 -I -B -S Research/ProjectVectors/stage.py ../project-main "$OUT"
    bash "$OUT/scripts/project/build.sh" "$ABSOLUTE_XCODE_DIR" vectors
    PROBE="$OUT/.build/project/vectors/project-probe"

The stage receipt is `$OUT/stage.json`. Its expected SHA-256 is
`23c0bd0a5d3e0758ebb7a0dd79d4c2688c1a6afc29f804250c8fafc555a17ee7`.
The staged source changes only the probe, its private bridge and the Metal
host, and adds a capture helper. The original Metal kernels are unchanged.
The receipt does not cover external release objects or model files. Pin the
executable and verify the checkpoint independently in the test harness.

## Private run contract

Use one exclusive queue. The caller supplies the registered fixtures, verified
checkpoint through `OSCILLA_MODEL_DIR`, and a new empty absolute `VECTOR_DIR`
owned by the current user with mode 0700. Leave `OS_RESEARCH_ARCHIVE` and
`OS_PROBE_TIMING_ONLY` unset. Within that temporary directory's lifetime,
invoke the following command, capturing the four audited stdout rows privately.

    OS_CORE_QUEUE=1 OS_PROJECT_VECTORS=layer20 VECTOR_DIR="$VECTOR_DIR" \
      "$PROBE" "$FIXTURES" 8192 shared vectors baseline agent_a agent_b chat

Repeat with 32704 in a separate empty directory. Require exit status zero,
check each 64-ID sequence and active cache digest against its frozen controls,
then verify the 13 file hashes in `capture.json` before local replay. Compare
the independent and grouped outputs bitwise to every native attended result.
Keep only sanitized reports. Remove the private directory immediately after
replay, also on errors. A supervising process must clean up interrupted runs.
Treat scratch bytes as sensitive. Do not publish or commit raw activations.

## Active layout

The first native submission consumes the first prediction at absolute position
N. After reduction pass two and before the output projection, a blit within
that command copies the rotated query and attended BF16 result. The host reads
append-only cache rows after all 63 native steps drain. It includes only rows
through position N and verifies the public digest again on every request.
Capture perturbs the encoder schedule and includes synchronous file writes.

| Prompt IDs | Public rows | Active suffix rows | Binary bytes across four requests |
| ---: | ---: | ---: | ---: |
| 8,192 | 6,144 | 2,049 | 16,601,600 |
| 32,704 | 30,660 | 2,045 | 44,825,600 |

Files are mode 0600 and little-endian. Each `qI.bin` and `outI.bin` holds
40 × 128 BF16 words in head order, where I is the zero-based request index.
`public.bin` and each `tailI.bin` contain six contiguous planes, first K then V.
For each, codes have shape [8, rows, 16] as packed uint32, followed by BF16
scales and BF16 biases, each [8, rows, 2]. No head pitch padding is stored.
The compact sorted metadata binds the 256-block reduction, layer index 20,
step 0, prompt length, case order, source revision, fixture pin and file hashes.
