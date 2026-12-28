# Independent native experiments

[The manifest](index.json) identifies 26 source changes from separate experiments. Each patch was replayed against its recorded parent in an isolated Git index and verified against the recorded target tree. These changes are archived for review and are inactive.

Follow the base and revision fields for a particular chain. Start at its earliest available parent in this repository or on codex/qwen-prefill-m4. In a disposable checkout, apply only the patches on that ancestry in parent-first order. Use git apply --cached and compare git write-tree to the tree field after every step. Original commit IDs identify research history. Applying a patch reconstructs source contents without recreating the original commit.

Keep competing implementations separate. The measured results and limitations are in the [engineering review](../Review/docs/prefill/project-cycle2/README.md).
