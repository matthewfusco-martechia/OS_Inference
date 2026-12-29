# Serial restore at 2,560 MiB

The [8K comparison](../../docs/prefill/project-cycle2/evidence/rs-8192-01/verified.json) completed all ten runs. The [32K comparison](../../docs/prefill/project-cycle2/evidence/rs-32704-01/verified.json) stopped on command 06. A process sample of 12,942,002,624 bytes exceeded the 12 GiB ceiling. The first six controls had verified 576 predictions including three incorrect agent answers. No loaded comparison, alignment gain or chat quality claim follows. The cleanup receipt confirms the synthetic export was removed.

This compound synthetic stress case asks whether a verified smaller public mapping lets a second background agent start at the ordinary KV ceiling while a maximum private foreground allocation remains live. A complete protocol result includes the prescribed refusals. **Answer quality, memory admission and dispatch eligibility are separate findings.** See the linked evidence for the two device outcomes.

## Scope and expected outcomes

[ProjectRestoreAdmission](../ProjectRestoreAdmission/README.md) exercised the native budget in isolation. This host uses the same serial v9 reader in every arm. It applies the pinned [fit overlay](../ProjectRestoreFit/README.md), records the real planner inputs and outputs at the single existing admission call, and substitutes a dedicated command handler. The release objects, engine, token matcher, generation, archive, owner lease and KV arithmetic remain unchanged. A different generated build directory keeps the regular probe intact.

| Order | Command | Required behavior on one new reader |
|---|---|---|
| 00–01 | fresh-a, fresh-b | Independent agent A and B, with no mapping or disk |
| 02–03 | fresh-edited-a, fresh-edited-b | Independent revised A and B |
| 04 | fresh-chat | Private foreground allocation and reference |
| 05 | save | Export only the authenticated baseline public prefix |
| 06–07 | stock, fit | Restore the unchanged project, interrupt A with chat, then serve B |
| 08 | stock-edited | Same operations after the midpoint edit. At 32K only, B must defer |
| 09 | fit-edited | Serve both agents and chat. At 32K only, then attempt to replace A and require deferral |

Each size uses the four original Orchard fixtures baseline, edit_at, agent_a and agent_b from the frozen 22-case manifest. The host checks every byte digest and requires exactly one public digit to change at offset 4,096 or 16,352. In memory only, the revised agent input joins the verified edit_at public portion to that same agent’s original private suffix. Its private grant stays in slot 0 or 1. Both revisions authorize the full cap of 6,144 or 30,660. The validator independently recomputes input hashes and reads the four expected answer fields at their registered offsets. Original agents and the save turn must reproduce the v9 fresh IDs and cache digests, including the previously incorrect 32K A answer.

The foreground fixture follows the v9 AdmissionContract edge construction at each size. It takes the first 2,048 agent_a IDs as a private slot-2 input with zero sharing, zero reuse and a 256-output allowance. It is a synthetic fragment of the registered input, with no ordinary chat quality claim. The serial host forces the full 256 predictions and 64 per agent or seed, including any IDs beyond stop. Every served loaded turn must equal its same-binary fresh counterpart on every prediction and active cache digest. The scorer keeps pre-stop answer and field results separate, checks the entire stream for other private tickets and reports failed agent controls even when later digests match. Any foreign ticket aborts. The original 32K A miss remains a failure.

A offers one ticket at its first remaining completed prefill boundary. This is 8,191 or 32,703 rows on full reuse and 6,144 or 18,396 on midpoint reuse. The reader must finish chat before A's first ID and return from A before B starts. The host audits all slots before service and after every outer operation. Deferrals require the actual memory error, zero callbacks, the expected negative admission and identical before/after state, including an absent B in 08. There is no retry or alternate fallback on rejected storage or a bad hit.

| Predicted B admission, MiB | Unchanged both | Edited stock | Edited fit |
|---|---:|---:|---:|
| 8,192 | 720 | 900 | 810 |
| 32,704 | 1,800 | 3,060 | 2,430 |

One 46,080-byte KV row covers all layers. Public and private pitches each round up to 512 rows on a 16 KiB page host. The paused A charge is only its unpublished tail. The foreground spends the existing 112.5 MiB reserve. B keeps A and chat, and renews the reserve. A later 32K midpoint A replacement needs 3,172.5 MiB because A's original tail still exists at admission. Usage reports retained allocations after each commit. During nested chat, the not-yet-committed A allocation appears only in the planner’s in-flight charge. The probe cannot establish a physical memory bound or authorize a new hardware route.

## Offline verification

From the review root, Python 3.11+ and the same public dependencies as [ProjectRestoreFitCheck](../ProjectRestoreFitCheck/README.md) suffice. The tests use synthetic digit arrays, public v9 controls, simulated traces and fake build hashes. The optional second invocation checks a disposable source stage in this directory against the actual sibling tree. Neither command invokes a compiler, model, device or queue.

~~~sh
D=Research/ProjectRestoreService
python3 -I -B -S "$D/test_service.py" -v
python3 -I -B -S "$D/test_service.py" --parent ../project-admission -v
~~~

## Supervised build and collection

Only the queue owner should build and collect. Use a new private absolute source slot S and the same pinned Release input location XCODE as the upstream fit trial. The parent must be v9 `888664cc3d97e8681d0f29c0c21ce7994b4ffa1b`. The generated service tree hashes to `d395401995658e911359b2f54150c6bc26dbe5c7bf7aeeb3172a5196648d8d73`. Its stage.json must hash to `d6b9a12e56d25ca5e4dbaa1b8e3ccdda9bafb7125a43db7d86c28b76ba33d4c1`.

~~~sh
umask 077
D=Research/ProjectRestoreService
P=../project-admission
python3 -I -B -S "$D/stage.py" --parent "$P" --out "$S"
bash "$S/scripts/project/build.sh" "$XCODE" service serial
python3 -I -B -S "$D/stage.py" --parent "$P" --out "$S" --check-build
B="$S/.build/project/service/project-probe"
~~~

Before registration, independently review the actual sealed 8K and 32K fitted trials and their external plan pins and evidence digests. Both must replay completely on the same fit build. The 32K parent must bind the reviewed 8K parent. The service binary must be distinct and use the same Release objects. `--reviewed-fit` is an explicit supervisor acknowledgment. A Python replay cannot independently attest device provenance, authorization or lock ownership. Never substitute test fixtures or local mocked receipts.

Use the pinned tokenizer T, Python with tokenizers 0.22.2, the registered 22-case fixture directory F and new private directories DATA and EXPORT. Save the emitted plan PIN separately. Invoke **run only** inside one supervised exclusive queue acquisition with OS_CORE_QUEUE, OS_LOCAL_M5_QUEUE and OS_REQUIRE_POWER set to 1, OSCILLA_MODEL_DIR pointing at the pinned local model and no inherited archive, service, plan, fit or timing override. Nothing here acquires that lock. The following is Bash array syntax.

~~~sh
R="$D/study.py"
deps=(--tokenizer "$T" --fit8 "$FIT8" "$PIN8" "$SHA8" --fit32 "$FIT32" "$PIN32" "$SHA32")
native=(--base "$P" --binary "$B" --reviewed-fit)
"$PY" -I -B "$R" init "$DATA" --size 8192 "${deps[@]}" "${native[@]}"
# Under the exclusive supervisor, once, after retaining PIN.
"$PY" -I -B "$R" run "$DATA" --pin "$PIN" --fixtures "$F" "${deps[@]}" "${native[@]}"
# After release, retain the reported evidence digest SHA independently.
"$PY" -I -B "$R" seal "$DATA" --pin "$PIN" --out "$EXPORT" "${deps[@]}"
"$PY" -I -B "$R" replay "$EXPORT" --pin "$PIN" --evidence "$SHA" "${deps[@]}"
~~~

After a complete reviewed 8K service replay, append `--short "$SERVICE8" "$SERVICE_PIN8" "$SERVICE_SHA8"` to deps for every phase. Use `--size 32704` and new DATA, PIN, EXPORT and SHA for the larger panel. The service build must match. Programmatic replay is `replay(folder,pin,evidence,tokenizer,fit8,fit32,short=None)` via runpy. Each dependency is a tuple of sealed directory, independent plan pin and independent evidence SHA.

## Wire contract and stop conditions

The child command is `project-probe FIXTURES SIZE service SIZE-service-NN ACTION`. Only the collector supplies the explicit service and plan flags. Fit is on solely at 07 and 09. An ephemeral key passes over stdin only for 05–09. The single JSON reply carries the command, plan, admissions, turns, snapshots, disk counters and peak MLX. Its monotonic entry is converted to an offset from parent spawn. All other child clocks are nanoseconds since entry. Nested turns are recorded in completion order. The sampler uses the full process lifetime. No first-text or speed gate applies.

Require a new private registration, unchanged source, release, binary, all ten checkpoint assets, original inputs and unchanged archive identity across reads. Use the fit collector's AC, swap, free-space, load and process gates including 640 seconds per child, at least two sampler observations, 1.5 s maximum gap, observed process and MLX peaks each below 12 GiB, and only a proven terminal poll race. Stop at the first error. An interrupted or partial trial cannot qualify, resume, or unlock 32K. A terminal failure permits sealing the verified prefix and sanitized failure counters. The collector omits paths, prompts, keys, archive and raw child streams from exports and removes private scratch on ordinary exit. Forced termination can still leave scratch. Attempt markers prevent silent retries.

This is single-lane synchronous service. It does not connect a live inbox to a restored reader, remove reserve, evict a slot or evaluate independent arrival latency. No activation, release or ordinary chat quality follows from a successful stress case.
