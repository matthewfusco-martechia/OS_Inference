# Decode interruption diagnostic

This preregistration uses the isolated OS_PROJECT_DECODE_CHAT probe, the synthetic
8,192-ID agent fixtures and the 41-ID private ticket from the classic chat study.
Use the frozen driver and tokenizer checks from a0098c2. The SHA-256 of the
compact JSON schedule followed by a single LF is
`3be39360b4bfcd58f0e5b93745964a04df39f967777612ef156a3ad4e33c6d45`.

Each of nine jobs starts a new process. First run fresh agent A, fresh agent B,
fresh ticket and the ticket alone through the project reader. Then queue A and B
together. After A emits ID 8, compare serving the ticket after A completes
with pausing A to serve it immediately. Repeat after ID 20 with the order
reversed. In a separate ninth job, pause at ID 8, cancel the ticket at its
fourth ID, retry it from scratch and resume A before starting B.

Record the compiled probe digest before running under the existing hardware
queue. Keep the new output folder private. Only the first command runs inference.

```sh
python -I -B scripts/project/decode_chat.py run FIXTURES DIR/8192-decode --binary PROBE --binary-sha256 SHA
python -I -B scripts/project/decode_chat.py replay DIR/8192-decode --binary-sha256 SHA --tokenizer TOKENIZER
python -I -B -S scripts/project/decode_chat_test.py
```

Record the emitted evidence digest and pass it back with `--pin` on later replay.
The 16 completed non-reference requests must match all 1,024 forced IDs and all
16 active cache digests and lengths. Require exact answers, no foreign synthetic
tickets even after a stop, matching allocations and a preserved empty slot on
cancellation. Only B may reuse the 6,144-ID public prefix. Check the four
cancelled IDs separately against fresh. The retry wait starts at the original
arrival and is excluded from both pairs.

Report each pair separately. Positive visible savings mean an earlier visible
ticket response. Positive finish deltas mean a later final ID for agent B.
Serial wait includes the time until A's first ordinary stop, its forced tail
through ID 64, then a gap including audit work. These durations cannot predict
normal stop-on-EOS service. Completion uses the common request clock and includes
earlier audits. Process elapsed also includes startup and final audits. Sampled
resident peaks can miss spikes. Two arrivals and a single retry cannot establish
tail latency, general isolation or deployment readiness.
