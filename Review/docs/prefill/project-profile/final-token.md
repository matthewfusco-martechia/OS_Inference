# Bounding memory during the diagnostic's final input token

The [first Metal probe](README.md) samples allocation counters at each
multi-row submission and reports MLX's cumulative peak after the last
input token. In the rejected long diagnostic, the peak was larger than
any submission sample. The process monitor's largest readings arrived
near the end. This suggests checking allocations outside the measured
multi-row stages. It does not establish which operation caused the peak.

## Hypothesis

The installed model handles the final input token through ordinary MLX.
With the chunk cache, this can materialize a dense BF16 key and value
history per layer. Across 40 layers at 32,704 tokens, the combined logical
size is `40 × 2 × 32704 × 8 × 128 × 2` bytes. Peak allocation depends
on how long these tensors live.

The first probe increased the command buffer limits to keep asynchronous
stage evaluations together. In the pinned MLX revision, GPU evaluation
retains input buffers until command completion. A final-token graph
submitted together can therefore hold many layers' temporary histories.
Reducing the command limits globally could split the multi-row evaluations
whose first command buffers the probe measures.

The separate variant changes only the final single-token graph. Before
updating the caches at layers 4, 8, through 36, it evaluates the incoming
K and V tensors. These depend on the prior layers' hidden states. Each
boundary completes the preceding four layers before building more of the
graph. No extra cache update or quantization is introduced. The nine
additional waits stay inside the reported first-token latency. Their
elapsed times include useful computation and cannot be interpreted as
pure synchronization overhead.

The measured multi-row graph, C++ probe, maximum six pending buffers,
MLX limits, clock domains, prompt IDs, installed controls and native
generation stay unchanged. A difference between two instrumented runs
does not establish a production improvement.

## Reproduce

Use the same private host and working directory as the first probe, with
its stage receipt, original support tree and executables present. The new
stager verifies the parent hashes and refuses existing destinations.

```sh
python3 -I -B -S "$SRC/project_tail_test.py"
python3 -I -B -S "$SRC/project_tail_stage.py"
for b in m5tails m5taill; do bash "build$b.sh" "$b" || exit; done
PIN=$(python3 -I -B -S "$SRC/project_tail_run.py" "$OUT" --init --length 32704)
```

Use a fresh output directory for each pair. Under the serial host queue,
run index 0 for the installed control and 1 for the diagnostic. Allow the
host to become idle before each launch. Then replay the compact records.
Register with length 8192 to repeat the procedure for the short prompt.

```sh
"$PY" -I -B "$SRC/project_tail_run.py" "$OUT" --pin "$PIN" --index "$I"
python3 -I -B -S "$SRC/project_tail_run.py" "$OUT" --pin "$PIN"
```

The separate tail file records the number of preceding layers, elapsed
nanoseconds since prompt start, checkpoint evaluation nanoseconds, active
bytes, cached bytes and cumulative peak active bytes. The initial and
final snapshots have zero checkpoint duration. The increase between
the cumulative peaks only measures new high-water marks. It cannot
account for all allocations. The sampled process peak can miss spikes.

Replay invokes the original monitor, clock, prediction and command-trace
checks. It rejects a zero-byte sample, changed power, swap-outs, an
incorrect layer sequence or either sampled process peak reaching
12 GiB. Process polls with no reading are reported separately. The
prior failed profile stays rejected regardless of this result.
