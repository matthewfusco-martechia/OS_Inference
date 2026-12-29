# Can agent A receive the public K32 prefix?

The [shared K32 study](../ProjectSharedKeys/README.md) always ran A first. A created the mapping from its own prompt, so only B exercised the cache hit. This experiment repeats that order and reverses it. A remains slot 0, B slot 1 and the independent chat slot 2. Only the order changes between the two loaded processes.

## Fixed workload

Use the same new binary for five separate processes. The probe accepts only the following suffixes after `project-probe FIXTURES 32704`.

~~~text
combined 32704-receiver-000 natural 0 0 alone agent_a
combined 32704-receiver-001 natural 0 0 alone agent_b
combined 32704-receiver-002 natural 0 0 alone chat_short
combined 32704-receiver-003 natural 1 1 contract agent_a agent_b chat_short
combined 32704-receiver-004 natural 1 1 contract agent_b agent_a chat_short
~~~

The controls run independently with no sharing. Each loaded command starts with an empty authorized reader. The 160-token ticket arrives 250 ms after the producer starts and is served at the first eligible synchronized layer of its first 2,044-token chunk. The producer resumes and seals 30,660 public rows. The receiver cancels after four predictions, then retries against the same mapping. Natural stops include the first 151643 or 151645, with a 64-ID ceiling.

The existing combined events retain their field names and monotonic clocks. Event order is producer, receiver, chat. The chat commits first. Require each loaded turn's prompt hash, stopped IDs and logical active cache digest to equal its own direct control. Require a full public hit only for the receiver. In command 004 the slot sequence must be 1, 0, 2. Both cancellation audits must show exactly slots 1 and 2, with their original digests. Require the cancelled IDs to equal the first four of A's retry. Command 003 applies the same checks with agent slots reversed. Both final audits cover all three slots before revocation. Require the foreign-owner rejection, one removal and three rejected revoked operations. The original acknowledgment follows the reports.

The cap stays at 2,560 MiB. Both directions plan for 36,352 allocated rows of 48,640 bytes, or 1,686.25 MiB. The largest admission is 1,805 MiB including the protected chat reserve. The cancellation attempt and retry never hold two receiver allocations at once in the reader's ledger. This calculation excludes process resources such as weights and MLX scratch.

## Source checks and staging

Run from the research root. Without the combined checkout, the first command runs only the portable tests. The other two commands check sources in memory.

~~~sh
R=Research/ProjectSharedReceiver
python3 -I -B -S "$R/test_stage.py"
python3 -I -B -S "$R/test_stage.py" --combined ../project-combined
python3 -I -B -S "$R/stage.py" --combined ../project-combined
~~~

The combined inventory is pinned to revision `17f588fd5390862e688b91859d83eeaf2ef7096e`. The parent stage SHA-256 is `cfb7081532a8f1e58d3538c54882ceca9e38a020a9094b548236ae765a26c7b1`. The receiver stage SHA-256 is `01db7d9cdaa3f29243a66cac0973d48a26e60f163683504e58665ab27892bc38`. Four generated Swift files differ. The builder, model binding, native sources, numerical kernels and execution profile match the parent.

For a supervised trial, set `SLOT` to a new private directory under `.build` and `XCODE` to the pinned Release dependency tree. Verify both printed hashes against the receiver stage. Use the existing exclusive queue and independent collector for all device work.

~~~sh
python3 -I -B -S "$R/stage.py" --combined ../project-combined --out "$SLOT"
bash "$LOCK" /bin/bash "$SLOT/build.sh" "$XCODE"
python3 -I -B -S "$R/stage.py" --combined ../project-combined --out "$SLOT" --check
~~~

The Python tests inspect source, planning and registration. They cannot establish native execution or parity. The all-slot audits check logical state, including the absence of a cancelled receiver. They cannot prove physical erasure of speculative rows. These inputs have already been seen, and the cancellation work is intentional. Treat the experiment as a correctness check only.
