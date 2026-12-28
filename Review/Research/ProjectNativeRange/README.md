# Original position frequencies inside 32,768 total tokens

Test whether the reference model’s position policy affects the nine seen retrieval prompts. The control is the existing 4× YaRN, 131,072-position G64 study binary. The candidate reads the aligned profile with native RoPE and a configured limit of 40,960. This experiment admits only 8,192 or 32,704 prompt IDs plus 64 forced greedy predictions. It leaves capacity above 32,768 untested.

The comparison uses identical 4-bit weight shards, tokenizer inputs and synthetic prompts. Only rope_scaling and max_position_embeddings may differ in the configuration. Both arms use affine 4-bit KV in groups of 64 and the same balanced 2,048 or 2,044-ID chunks. This last guard matters. In the frozen Swift adapter, selecting an unscaled directory by itself would disable the BF16 current-chunk path. This isolated build explicitly preserves it, keeping older rows compressed. Both the prompt model and native decoder use their existing native position implementations.

The scope fingerprint includes the full aligned checkpoint identity, cache layout, position policy and limits. The CLI requires the matching scope argument and exact prompt hash. The reader verifies native context and authorizes the precise prompt vector once in the C++ engine. The decoder consumes that authorization, checks the prompt again, rejects unexpected capacity or precision, disables prefix matching and clears the temporary state. One process serves one request. The reported cache identity combines the registered scope and the hashed input. It is a namespace for identifying a trial. It does not attest to the contents of the final active KV. The build exposes no persisted cache or project sharing.

## Run and reproduce

Use the same PY, T, G64, XCODE and OSCILLA_MODEL_DIR as in the [selective screen](../ProjectSelective/README.md). Keep OSCILLA_MODEL_DIR pointed at the original 128K control. A is the existing aligned 14B 4-bit directory. The collector requires the same weight files under both roots, checks the other eight file hashes and configuration differences before registration, and hashes all ten active inputs and executable before and after each trial. It verifies the same Release object hashes as the archived G64 probe.

~~~bash
R=Research/ProjectNativeRange
S=.build/project/native64
"$PY" -I -B "$R/range_test.py" --tokenizer "$T"
python3 -I -B -S "$R/stage.py" --out "$S"
bash "$S/build.sh" "$XCODE"
"$PY" -I -B "$R/range_check.py" init "$D" --tokenizer "$T" \
    --aligned "$A" --g64 "$G64" --candidate "$S/oscilla"
~~~

Select new private S and D directories. Verify the stage digest before building. Freeze the printed plan PIN before any process. Run each index from 0 through 17 once on the exclusive M5 queue with AC and both queue flags. The process cannot retry a spent index. Keep logs and pins outside D.

~~~bash
"$PY" -I -B "$R/range_check.py" run "$D" --index "$I" --pin "$PIN" \
    --aligned "$A" --g64 "$G64" --candidate "$S/oscilla"
"$PY" -I -B "$R/range_check.py" replay "$D" --tokenizer "$T" --pin "$PIN" --partial
~~~

Stop on the first regression. Omit --partial for complete replay. Preserve evidence_sha256 separately and pass --evidence SHA when rechecking the evidence. Only the unchanged 128K profile supplies the tokenizer during offline replay. The offline helper dependency set is shared with the selective study. Replaying the trial records requires no binary or model weights.

| Registration | SHA-256 |
| --- | --- |
| Aligned config | a54ec18ffe24f3c909e9556471dc156ed9b3b61b872008831c7cba9d4768b4a5 |
| Aligned ten-file identity | 59f87f1f65d961c198cf7c93dee17b50d89be24c9d153157d16b15adaf19bea1 |
| Native range scope | f97e96613717a4b5db45ce9117ea6ab54699e6ddc3e216025a3de77e6877b119 |
| Generated sources | 2a0a6d8671a8e833bce1a754642e88aac8de0756c5876db0dcc6d9f1acea10c5 |
| Initial candidate executable | a4a68b9e7379664e2ebedc6b946dba8b78621e14d5625be359a5dbd49da72dd8 |
| Initial paired plan | c9384a5da7f865a7b94fc13ca3737ed3e945593fcecf231d3dc0ae6609a3af0d |

## Scope of a positive result

Use the same order, strict and field-level guards, power, sample coverage and 12 GiB screen as the selective study. Every control must reproduce the 64 archived predictions. Any candidate difference is a numerical profile change. Compare pre-stop answers, first differences, post-stop disagreement and exact scores explicitly. A complete quality gain with no regression permits independent testing only. A timing comparison on two arithmetic profiles cannot establish exact-engine speedup. The [Mac acceptance](../../docs/M1-acceptance.md) 32,768-input test uses a different cache, answer contract, number of records and total budget. Its existing results are separate.
