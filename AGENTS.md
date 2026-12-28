# OS Inference agent instructions

Keep `main` stable. Commit and push each completed milestone to its owning branch. A documented rejection or interrupted experiment can close a milestone when the evidence and decision are ready.

## Choose the destination

| Branch | What belongs here |
| --- | --- |
| `research/performance` | Native Metal kernels, matrix multiplication, attention, prompt processing, generation speed and fallback comparisons |
| `research/concurrency` | Shared histories, memory budgets, session isolation, scheduling, chat responsiveness and cancellation |
| `research/intelligence` | Retrieval, model and cache precision, scoring, answer quality and independent correctness checks |
| `development` | Reviewed, compatible work integrated from the research branches after validation |
| `main` | Stable releases only. Never push or merge a research milestone directly here. |

Split cross-track work into scoped commits for the owning branches. Integrate compatible changes on `development`. Keep experiments disabled by default and preserve the standard engine and MLX fallback.

## Close each milestone

1. Fetch the current remote tips. Start from the latest destination branch in an isolated checkout. Leave active benchmark inputs, working trees and device locks untouched. When importing from a separate research repository, port only reviewed changes and keep private Git history out of the public repository.
2. Record the hypothesis, baseline, acceptance criteria, result, first failure if any, and decision. Separate interrupted runs from scored timings. Include relevant tests and reproducible evidence. Follow [CONTRIBUTING.md](CONTRIBUTING.md) and the [milestone handoff](https://github.com/matthewfusco-martechia/OS_Inference/blob/development/Review/docs/prefill/project-cycle2/HANDOFF.md).
3. Run the applicable checks and review the staged diff. Keep credentials, personal paths, device IDs, model weights, private histories, sensitive captures, build products and temporary logs out of Git. Use one exclusive benchmark queue per device. Preserve reserved evaluation inputs until eligible.
4. Commit the scoped changes and push explicitly to the owning branch. Never force-push. If the remote moved, reconcile the newer commits and repeat the checks. Validate the integrated tree separately before making any release claim.
5. Verify the full remote commit ID for each updated branch and confirm that `main` stayed unchanged. Report the branch, commit link, tests, limitations and any unpushed work or blocker. Carry unfinished work into the next handoff.
