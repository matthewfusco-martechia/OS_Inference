"""Greedy replay checks for the Qwen3-14B prompt adapter. Run under the Mac inference lock."""
import argparse
import json
import os
from pathlib import Path
import runpy
import tempfile

api = runpy.run_path(str(Path(__file__).with_name("long_context.py")))
compare = api["compare"]
check = compare["check"]


def verify(model, executable, reference, split_prefill=False):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    check(json.loads((model / "config.json").read_text()).get("rope_scaling") == api["YARN"],
          "Use the extended Qwen3-14B profile")

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    def make(room, question, length):
        intro = encode("<|im_start|>user\nUse the meeting record and ignore the archive.\n"
                       f"The design review is in room {room}. It starts at 14:20 and lasts 45 minutes.\n")
        tail = encode("\nEnd of archive.\n" + question + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        filler = encode("Archive entry. Closed ticket with no meeting changes.\n" * 300)
        data = intro + filler[:length - len(intro) - len(tail)] + tail
        check(len(data) == length, "Wrong test length")
        return data

    room = "Which room hosts the review? Return only the room name."
    rows = [
        ("time", make("Maple", "What time does the review end? Answer only in HH:MM.", 2050), 0, "15:05"),
        ("room", make("Maple", room, 2050), 1025, "Maple"),
        ("early edit", make("Birch", room, 2050), 0, "Birch"),
        ("different chunk size", make("Birch", room, 2052), 0, "Birch"),
        ("short input", make("Birch", room, 192), 0, "Birch"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for i, (_, ids, _, _) in enumerate(rows):
            p = Path(tmp) / f"{i}.json"
            p.write_text(json.dumps(ids))
            files.append(p)
        options = ["--kv-bits", "4", "--max-tokens", "24"]
        additional = [item for p in files[1:] for item in ("--independent-ids", p)]
        mode = "split_prefill" if split_prefill else "dense_prefill"
        flag = "--split-prefill" if split_prefill else "--dense-prefill"
        batch = compare["run"]([executable, "probe", files[0], *additional, *options, flag])
        turns = [batch] + batch["independent"]
        check(len(turns) == len(rows), "Missing output")
        results = []
        for (name, ids, reuse, answer), path, turn in zip(rows, files, turns):
            baseline = compare["run"]([reference, "probe", path, *options])
            check(baseline["prompt_ids"] == turn["prompt_ids"] == ids, "Prompt mismatch")
            check(turn[mode] and turn["reused_tokens"] == reuse, f"Wrong reuse for {name}")
            check(not baseline.get("dense_prefill") and not baseline.get("split_prefill")
                  and baseline["reused_tokens"] == 0, "Not a fresh control")
            if split_prefill:
                check((turn["split_projections"] > 0) == (len(ids) > 2048), f"Wrong path for {name}")
            compare["identical"](baseline, turn, 24)
            tokens = turn["token_ids"]
            stop = next((i for i, t in enumerate(tokens) if t in (151643, 151645)), len(tokens))
            actual = tok.decode(tokens[:stop], skip_special_tokens=True).strip()
            results.append(dict(case=name, input_tokens=len(ids), reused=reuse, identical=24, expected=answer,
                                actual=actual, correct=actual == answer, prompt_sha256=compare["fingerprint"](ids),
                                tokens_sha256=compare["fingerprint"](tokens)))
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--executable", type=Path, default=compare["CLI"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-prefill", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    os.environ["HF_HUB_OFFLINE"] = "1"
    results = verify(Path(os.environ["OSCILLA_MODEL_DIR"]), args.executable, args.reference, args.split_prefill)
    with args.output.open("x") as out:
        json.dump(results, out, indent=2)
        out.write("\n")
    print("All forced tokens matched.", sum(x["correct"] for x in results), "correct answers out of", len(results))
