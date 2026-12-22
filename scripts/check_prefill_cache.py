"""Compare active cache bytes for grouped prefill and a follow-up edit.

Requires a separate build with docs/prefill/cache-audit.patch applied.
Never include these runs in time-to-first-token measurements.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prompts(tokenizer):
    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    head = ids("<|im_start|>user\nFind the Python function labelled CURRENT. Ignore old build notes "
               "and calculate what the print line outputs. Reply only with the resulting number.\n")
    code = ids("\nCURRENT\ndef book(count):\n    ready = count - 3\n    return 4 * ready\n\n")
    rng = random.Random(22818)
    logs = ids("\n".join(f"Build {rng.randrange(1000,9000)} skipped on runner {rng.randrange(67)} "
                         "because the previous job is incomplete." for _ in range(500)))
    for value in (18, 21):
        tail = ids(f"\nprint(book({value}) + book(7))<|im_end|>\n"
                   "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        room = 7168 - len(head) - len(code) - len(tail)
        row = head + logs[:1950] + code + logs[1950:room] + tail
        require(len(row) == 7168, "Changed prompt length")
        yield row


def probe(executable, files, grouped, through_eos):
    limit = 512 if through_eos else 64
    command = [str(executable), "probe", str(files[0]), "--max-tokens", str(limit), "--kv-bits", "4"]
    if through_eos:
        command.append("--stop-at-eos")
    if grouped:
        command.append("--grouped-prefill")
    if len(files) == 2:
        command.extend(["--independent-ids", str(files[1])])
    run = subprocess.run(command, text=True, capture_output=True, timeout=340)
    if run.returncode:
        raise RuntimeError(run.stderr[-500:])
    result = json.loads(run.stdout)
    replies = [result] + result.get("independent", [])
    seen = re.findall(r"state 7168 (\d+) ([0-9a-f]{64})", run.stderr)
    require(len(seen) == len(replies) == len(files), "Expected one cache digest per prompt")
    return list(zip(replies, seen))


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--through-eos", action="store_true",
                        help="Stop at EOS or 512 tokens instead of forcing 64 predictions")
    args = parser.parse_args()
    require(not args.output.exists(), "Output already exists")
    tokenizer = Tokenizer.from_file(str(Path(os.environ["OSCILLA_MODEL_DIR"]) / "tokenizer.json"))
    pairs = list(prompts(tokenizer))

    def answer(tokens):
        end = next((i for i, t in enumerate(tokens) if t in (151643, 151645)), len(tokens))
        return tokenizer.decode(tokens[:end], skip_special_tokens=True).strip()

    results = []
    with tempfile.TemporaryDirectory() as tmp:
        files = [Path(tmp) / f"{i}.json" for i in range(2)]
        for path, row in zip(files, pairs):
            path.write_text(json.dumps(row))
        tests = probe(args.executable, files, True, args.through_eos)
        for i, (output, digest) in enumerate(tests):
            control, ref = probe(args.executable, [files[i]], False, args.through_eos)[0]
            require(control["prompt_ids"] == output["prompt_ids"] == pairs[i], "Different prompt IDs")
            require(output["grouped_prefill"] and not control["split_prefill"], "Wrong execution modes")
            require(control["reused_tokens"] == 0 and output["reused_tokens"] == [0, 5376][i],
                    "Incorrect cache boundary")
            require(output["overlapped_attention"] == [39, 0][i] and output["split_projections"] == 195,
                    "Unexpected projection path")
            require(int(digest[0]) == int(ref[0]) == 7168 * 40 * 8 * 2 * 72, "Changed cache size")
            original, updated = control["token_ids"], output["token_ids"]
            if args.through_eos:
                require(0 < len(original) <= 512 and 0 < len(updated) <= 512, "Invalid output length")
            else:
                require(len(original) == len(updated) == 64, "Wrong output length")
            data = json.dumps(pairs[i], separators=(",", ":")).encode()
            results.append(dict(
                input_tokens=7168, reused=output["reused_tokens"], active_bytes=int(digest[0]),
                input_sha256=hashlib.sha256(data).hexdigest(), candidate=digest[1], reference=ref[1],
                identical_state=digest == ref, matched=sum(a == b for a, b in zip(original, updated)),
                candidate_answer=answer(updated), original_answer=answer(original), expected=["76", "88"][i],
                candidate_ids=updated, reference_ids=original))
    with args.output.open("x") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    for result in results:
        require(result["identical_state"] and result["candidate_ids"] == result["reference_ids"],
                "Cache or prediction difference")
        require(result["candidate_answer"] == result["original_answer"], "Different decoded answers")
        print(result["matched"], "matched predictions, numeric-only answer correct:",
              result["candidate_answer"] == result["expected"])
    print("Matched active caches and predictions for the program and its edit.")


if __name__ == "__main__":
    main()
