# Measuring two different peaks in the fitted project study

The [capped 32K observation](../ProjectRestorePeak/README.md) placed the largest sampled process value of the edited session inside B's turn. Both unchanged sessions peaked during the foreground ticket. A single change cannot target both observations. Use two independent registrations, archives, binaries and frozen orders.

| Study | First launch | Subsequent service actions | Question |
|---|---|---|---|
| chunk | 05 synthetic save | 09 stock, marked, marked, stock | Does B's last existing evaluation capture both memory peaks twice? |
| tile | 05 synthetic save | 06 stock, full, tail64, tail64, full | Can the final 64 head rows preserve the logits for the delivered prediction? |

The models, inputs, declarations, grants, private tails and 192 MiB loaded allocator setting stay fixed. Every new process gets a new attempt marker linked to the previous record. Slot number identifies the attempt within the registration. Service number retains the parent's action and admission policy. The cap changes on the loaded services only. The verified capped run remains the comparator. Its independent fresh checks failed on three of four agent answers. Charge every error again and leave the 2,048+256 ticket unscored.

## How a record earns a comparison

1. Replay the original 8K and 32K fitting, service and capped trials from the pinned public indices. Check the native six-object inventory and all 20 Release inputs. Refuse a different grant, model, prompt, reference, plan, binary, marker order, reply structure or ledger. Require matching forced predictions, active cache digests, branch snapshots, disk counters and refusals on **every** repeated action, including 06 and 09.
2. Validate [nested clocks and active lifetimes](../ProjectRestoreWitness/README.md) on each complete process. Preserve stop guards on incomplete runs. Collect a separate monotonic span around each successful footprint sample in the parent. A confirmed exit-only miss has no span. Limits include the existing warm-idle gate, AC power, zero additional swap-outs, timeouts, disk reserve and the strict 12 GiB ceiling. A periodic sample cannot exclude a short transient.
3. For [chunk observation](../ProjectRestoreChunkMarks/README.md), attribute the sampled maximum only when every tied sweep fits strictly inside the same original evaluation. Count where MLX first reports its final high across the paired reads separately. The final-evaluation hypothesis requires both marked processes to place both highs in evaluation eight. The independent [display check](panel.py) also vetoes any marked active reading below the memory still held for A and chat at B's entry. This extra veto preserves the registered collector and its earlier verdict.
4. For [head projection](../ProjectRestoreTile/README.md), require the same digest of all 151,936 finite BF16 words on all four instrumented launches before credit. The unmodified stock receipt has no such digest. Compare both orders as A minus B including the synchronization and digest cost. This pilot cannot establish a population tail or authorize rollout. A smaller tensor, an allocator reading and a process peak are different measurements.

A fresh temporary synthetic archive exists only inside a single supervised run. Its ephemeral key travels through stdin. The supervisor checks the archive before and after each load, wipes the key and cleans the private temporary directory on exit. Failed or abandoned registrations remain occupied. Keep the unmodified engine and MLX fallback.

## Offline replay

Use the research root and Python with the registered tokenizer support. No model is required. Pass the sealed directory, plan SHA-256 and evidence digest for the selected run. Each study has a distinct pin.

~~~sh
D=Research/ProjectRestoreChunkProbe
"$PYTHON" -I -B "$D/test_study.py" --tokenizer "$TOKENIZER"
"$PYTHON" -I -B "$D/study.py" replay "$DATA" --tokenizer "$TOKENIZER" --pin "$PIN" --evidence "$EVIDENCE"
~~~

The first command exercises synthetic copies, including rejected substitutions, reversed arms, overclaimed attribution and interrupted attempts. Omitting the tokenizer skips the linked cases. The independent display pass compares pinned scored parent data to each observed non-clock field and rechecks the timing chain. Full publication still requires the original tokenizer-based replay.

## Controlled measurement

Only an authorized owner with the pinned isolated build, synthetic fixtures, Release products and the single AC queue can run the next commands. Set STUDY to chunk or tile and use the matching source generator. Allocate a new private D for each irreversible trial. Set OSCILLA_MODEL_DIR to the verified local checkpoint. Do not enable the optional child flags in the parent shell.

~~~sh
umask 077
R=Research/ProjectRestoreChunkProbe/study.py
common=(--tokenizer "$TOKENIZER")
live=(--base "$PARENT" --binary "$BINARY" --xcode "$XCODE")
"$PYTHON" -I -B "$R" init "$D" --study "$STUDY" "${common[@]}" "${live[@]}" > "$D.pin"
PIN=$(cat "$D.pin")
bash "$LOCK" "$PYTHON" -I -B "$R" run "$D" --pin "$PIN" --fixtures "$FIXTURES" "${common[@]}" "${live[@]}"
"$PYTHON" -I -B "$R" seal "$D" --out "$DATA" --pin "$PIN" "${common[@]}"
~~~

Review the terminal receipt even when the run exits unsuccessfully. Publish only the validated prefix and approved failure guard. No reserved input, private context, raw key, map, build or capture belongs in an export.
