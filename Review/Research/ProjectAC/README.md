# What the M5 Pro waits for on external power

The experiment measures the time from prepared IDs to the first token on fresh documents with the Qwen3-14B 4-bit 128K research checkpoint. Both arms use 4× YaRN, 2,048-token maximum chunks, BF16 within a chunk, and affine4 history in groups of 64. Each command starts a process with zero reused IDs. Loading files, tokenizing the document and rendering the answer fall outside that clock. Compare only the two registered routes at the same length and power source.

The original route is the earlier stock research executable. The current route is the pinned packed projection path at 8,192 and the resident fused path at 32,704. These benchmark executables are separate from the signed app and the project-session reader.

## Procedure

Work from the existing private M5 pbench with the corresponding builds from the [earlier scheduling comparison](../../docs/prefill/scheduling/README.md). The script checks the exact binary and source fingerprints. A new build needs a fresh registration. Use a Python environment with tokenizers 0.22.2 for capture. Set SRC to the absolute path to this folder, D to a new private output directory and LOCK to the host's exclusive benchmark launcher. The two OS queue flags document entry through that launcher. They cannot acquire the shared lock themselves.

~~~bash
export OSCILLA_MODEL_DIR=../qwen/profile
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
bash "$LOCK" "$PY" -I -B "$SRC/controls.py" "$D"
# Save the printed SHA-256 as PIN, separate from the measurements.
for i in {0..19}; do
    bash "$LOCK" "$PY" -I -B "$SRC/controls.py" "$D" --pin "$PIN" --index "$i" || break
done
bash "$LOCK" "$PY" -I -B "$SRC/controls.py" "$D" --pin "$PIN" --finish
~~~

Do not append to a failed attempt. The launch guard waits for the original sampler to report at least 65% CPU idle on both readings and no more than 15% GPU use. The observation includes the unsuccessful readings before launch. The checkpoint inputs and executables are inspected during registration and finish. Each launch verifies its build, its headers and the measurement scripts. A later transient workload during the timed interval remains possible.

Each length starts with two separate dictionary cache audits. The four timing pairs then cover a dictionary and a maintenance log in both orders. The verifier reconstructs the plan, checks sample coverage, power continuity, zero swap-outs and a sampled peak below 12 GiB. It compares all 64 IDs, including those following an ordinary stop. Earlier output mistakes still count in positional accuracy. The target for 60% less waiting is 0.4 times the original mean. A win on a reused project cannot count toward it.

## Offline review

Use a checkout containing these scripts and the earlier evidence folders. D need only contain the records folder. The offline command does not inspect model tensors.

~~~bash
python3 -I -B -S "$SRC/test_controls.py"
python3 -I -B -S "$SRC/controls.py" "$D" --pin "$PIN"
~~~

The code uses the manifest SHA-256 from registration to reject changed plans. A separate receipt for the completed raw files protects the measurements themselves. A replay checks internal consistency. It cannot independently attest to the machine that produced the observations.
