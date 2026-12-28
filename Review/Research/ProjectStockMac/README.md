# Standard-command evidence

This folder pins the three comparison files from `scripts/project` in the isolated OS_Inference checkout at `888664cc3d97e8681d0f29c0c21ce7994b4ffa1b`. It lets an offline reviewer verify the command proposed for public-base integration. These snapshots are exact copies because the capture embeds a hash of its own source.

The ordinary CLI at the public base omits experimental scheduling fields. Its verifier rejects those fields. The Qwen research reader at `32e6b3b` emits them. The research verifier requires those fields with the original settings. Keep the evidence separate. Each verifier checks the same aligned model, stock comparison script, workload IDs, raw streams and timing gates.

Use the scripts from the corresponding build checkout to generate evidence. In this research folder, only replay and the offline tests apply.

~~~bash
"$PYTHON" -I -B Research/ProjectStockMac/milestone_test.py --tokenizer "$TOKENIZER"
~~~
