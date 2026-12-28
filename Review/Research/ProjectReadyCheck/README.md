# One compatible replacement under the default budget

This diagnostic compares FIFO with a single bypass of an older request that actually hit the 2,560 MiB KV ceiling. The [prepared workload](../ProjectReady/README.md) fixes all four requests per size. Each fresh control has its own process. The same binary runs both policies under the same default cap.

## Collect on the registered host

Start in the research checkout with the [fixture generator](../ProjectReady/ready.py). Use Python with tokenizers 0.22.2. Set PY to the interpreter, M to the original aligned checkpoint, XCODE to the absolute directory of the pinned release dependencies, and F to a new private prepared-input directory. Use a separate native checkout at e296c49ab4b8d55c87c5c725425e11ce916327bd. Its build script takes the variant directory name before the build mode.

~~~bash
R=Research/ProjectReadyCheck
T="$M/tokenizer.json"
P=../project-ready/.build/project/ready-proof/project-probe
(cd ../project-ready && bash scripts/project/build.sh "$XCODE" ready-proof ready)
"$PY" -I -B Research/ProjectReady/ready.py --repo . --tokenizer "$T" --output "$F"
"$PY" -I -B "$R/check_test.py" --tokenizer "$T"
~~~

Choose separate new private directories D for N=8192 and N=32704. Register both before measuring. Each init prints one PIN. Record these externally. This checks the 23 native source and build files, all prepared inputs, exact executable digest and all ten checkpoint inputs. If this checker lives separately, append `--repo ../project-session` to each check.py and check_test.py command.

~~~bash
"$PY" -I -B "$R/check.py" init "$D" --n "$N" --binary "$P" --fixtures "$F" \
  --model "$M" --tokenizer "$T" --probe-repo ../project-ready
~~~

Run each index once inside the shared serial inference lock on AC power. The lock must set OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE to 1. Run the controls at both sizes before the paired comparisons. Keep any redirected output outside D. The driver checks the staged prompts, executable and model before and after each process. A failed invocation leaves its marker and cannot be silently repeated by the driver.

| Index | One process |
| --- | --- |
| 0, 1, 2, 3 | Fresh baseline, private chat, B, C respectively |
| 4, 5 | FIFO, bypass |
| 6, 7 | Bypass, FIFO |

~~~bash
"$PY" -I -B "$R/check.py" run "$D" "$I" --pin "$PIN" --binary "$P" \
  --fixtures "$F" --model "$M" --tokenizer "$T"
~~~

## Redacted export and offline replay

Choose a new OUT directory per length. Seal prints STAMP, the externally recorded digest of the redacted registry. The package contains the registered schedule and hashes, normalized numeric traces with synthetic predictions, and the recomputed report. Private stderr, model paths, prompt arrays and cache contents stay out.

~~~bash
"$PY" -I -B "$R/check.py" seal "$D" "$OUT" --pin "$PIN" --tokenizer "$T"
"$PY" -I -B "$R/check.py" replay "$OUT" --stamp "$STAMP" --tokenizer "$T"
~~~

The portable replay needs this checker, the original tokenizer, Research/ProjectReady/{ready.py,manifest.json}, docs/prefill/project-verification/manifest.json and scripts/project/{registration,chat,report,verify,workload,support}.py. It regenerates all eight prepared inputs on CPU. The probe, checkpoint, monitoring scripts and device are unnecessary for replay. The supplied stamp and source pins establish consistency relative to the local collector. A file cannot attest that a particular machine ran an executable.

## Interpret the report

Each policy run starts with a slot-0 owner seed and a private slot-2 ticket. The ticket fixture has Willow provenance. The fixed synthetic grant permits that exact private request on the Orchard reader with zero shareable rows. A separate foreign-scope call must fail before output. The older B uses slot 1. C is a permitted replacement of slot 0, including its old history until commit.

At 8K both calls fit in order. At 32K both policies must first return a real deferral for B at 3,060 MiB required and preserve both prior slots. FIFO releases all state on explicit owner instruction, serves B privately, releases B and then serves C privately. Bypass serves C using 30,660 authorized rows before that release, then serves B privately and releases B. The two policies leave different final histories. No cancellation, concurrent use or revoked lease is simulated.

The replay checks every one of 1,024 paired IDs per size, including post-stop IDs, and all 16 active cache digests against the corresponding four fresh controls. The accuracy denominator is those four controls and 13 requested fields. A private ticket belonging to another slot or owner invalidates the comparison. A wrong answer repeated identically can pass parity and still loses its task score.

The main work comparison sums measured calls after the chat, including actual refusal and release operations. An individual delivery sum ends at its 64th ID. The call clocks include in-call KV audit work and exclude preflights, surrounding snapshots and gaps. Positive FIFO-minus-bypass work means fewer active nanoseconds under bypass. No owner waiting duration, queue delay or normal user-visible speedup can be inferred. Sampled process residency is separate from the KV estimate. Any missed sample or observed peak at or above 12 GiB fails the sampling gate. The collector separately checks power and system swapouts. Observations can miss transient peaks. No release decision follows from this screen.
