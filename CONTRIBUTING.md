# Contributing to OS Inference

For a default engine change, branch from `main`. For work on an existing experiment, use its [research branch](README.md#choose-a-branch) as the base. Keep each comparison specific to a model, hardware configuration and generation mode.

## Before opening a pull request

1. Run `scripts/check.sh` from the repository root on an Apple silicon Mac. With no model configured, this checks the Swift build and quick unit tests. The script prints checks it could not run.
2. For engine changes, point `OSCILLA_MODEL_DIR` at the aligned Qwen3-14B target and `OSCILLA_4B_MODEL_DIR` at the Qwen3-4B-Instruct-2507 4-bit regression checkpoint. Run `lockf -k /private/tmp/oscilla-heavy-inference.lock scripts/check.sh --strict`. Add `--full` for the slower suites.
3. Describe the change, the reference revision and the checks that ran. Identify skipped or failed checks explicitly. Include a small reproducer for a numerical mismatch.
4. For a speed or memory claim, attach the paired measurements or link to committed results. Include the hardware, model revision, context length, cache precision, sampling settings, run order and any other active workloads.

## Comparing changes

Keep the reference implementation and test fixtures fixed during a comparison. For an exact execution change, compare the complete prediction sequence and the visible answer separately. For attention changes, also check the active cache. Record first-token latency, decode throughput and peak memory independently. See the [benchmark guide](docs/research.md).

Keep checkpoints, credentials, local builds, device IDs and personal paths out of commits. Use synthetic or openly shareable documents for reproducible tests. Include only the small fixtures needed to verify the implementation.
