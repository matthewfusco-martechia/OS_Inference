# Milestone 1: a usable engine on the Mac

Revised with owner approval on 2026-12-21. The Mac target for every test is Qwen3-14B 4-bit
(mlx-community/Qwen3-14B-4bit, a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4).
Keep Qwen3-4B-Instruct-2507 4-bit as a regression check against the Swift reference.
Use pinned MLX for the 14B reference because the original Swift engine only runs the smaller models.
"MLX" means mlx-swift-lm at the commit pinned in Package.swift, run in the same session, alternating with ours.

## Done means all of these pass

1. **Text in, text out.** `oscilla ask "<prompt>"` prints the answer as it is written. Today the engine only
   accepts token-number files through a benchmark program.
2. **Same output as MLX.** With fixed (greedy) choice, our tokens equal MLX's exactly on the short coding prompt
   (450 tokens written) and on a prompt of about 16,000 tokens (64 written). No tolerance.
3. **Not slower than MLX.** Writing speed, median of 5 alternating runs, is at least 0.97x MLX's on both prompts.
4. **Less memory than MLX.** Peak memory on the 16,000-token prompt is at most half of MLX's.
5. **Fast follow-ups.** A second question in the same conversation at about 16,000 tokens gets its first word in
   under 300 ms. The follow-up's tokens
   equal those of a fresh run over the whole conversation.
6. **A C++ library with a small Swift wrapper.** The core is C++ so it can later run beyond Apple devices; the
   graphics code sits behind one interface, Metal first. One public type: load a model, ask, stream the answer,
   ask again. The command-line tool is built on it. Library and wrapper compile for iOS (compile only; no phone
   run in this milestone). Each piece ported from the Swift engine must produce exactly the same tokens as it.
7. **One command checks it.** `scripts/check.sh` builds, runs the unit tests and runs tests 1, 2 and 5 at reduced
   length, in under 10 minutes on this Mac.
8. **Compare usable context.** In addition to the 16K test, compare 32,768 input tokens plus 64 generated
   tokens against MLX, with identical inputs and greedy outputs. Record time to first token, generation
   speed, peak process memory and whether each run completes. Check that the model can use information
   from the beginning, middle and end. Report a failed run or a wrong answer explicitly. A successful run
   sets a lower bound on capacity. It does not establish the maximum or a lead over another engine.

## Not in this milestone

- Guess-ahead decoding. Measured 2026-12-18: the copy-from-earlier-text version already in the code gives
  1.05 to 1.12 tokens per step on the coding prompt, so no real gain. Oxil's gain comes from a trained draft model.
  Milestone 2 starts with one measurement of a small draft model, and stops if it does not pay.
- Phone runs, compressed conversation memory, saving a conversation to disk, a server.

## How results are recorded

Speed and memory numbers come from a script in this repo that writes a result file. Timing is only taken when
the Mac is otherwise idle; on 2026-12-18 the same run varied from 49 to 99 tokens/s with the Mac in use.
