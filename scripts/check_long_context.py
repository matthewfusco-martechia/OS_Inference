"""Check the extended Qwen3-14B profile separately from the milestone tests."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile

api = runpy.run_path(str(Path(__file__).with_name("long_context.py")))
compare = api["compare"]
check = compare["check"]


def verify(directory, folder):
    cfg = json.loads((directory / "config.json").read_text())
    check(cfg.get("max_position_embeddings") == 131072 and cfg.get("rope_scaling") == api["YARN"],
          "Set OSCILLA_MODEL_DIR to the Qwen3-14B 128K profile")
    path = compare["FIXTURES"] / "coding_prompt.qwen3.ids.json"
    count = len(json.loads(path.read_text()))
    # A single rotation rounding difference on this input can change prediction 18.
    reference = compare["mlx"](path, count, 128)
    exact = compare["native"](path, 128)
    compare["identical"](reference, exact, 128)
    results = {"yarn_coding_bf16": dict(generated=128, identical=True, matching_positions=128,
                                        tokens_sha256=compare["fingerprint"](exact["token_ids"]))}

    text = folder / "first turn.txt"
    text.write_text("The dispatch number for Lake Street is 481726.\nReply with only the dispatch number.")
    chat = subprocess.run([compare["CLI"], "chat", "--kv-bits", "4", "--prompt-file", text,
                           "--max-tokens", "24"], input="What was the dispatch number? "
                           "Reply with just the number.\n/quit\n", capture_output=True, text=True)
    replies = chat.stdout.strip().splitlines()
    check(chat.returncode == 0 and replies == ["481726", "481726"], "File chat or follow-up failed")
    results["chat"] = dict(replies=replies)

    oversized = folder / "oversized.json"
    oversized.write_text(json.dumps([143] * (131072 - 63)))
    result = subprocess.run([compare["CLI"], "probe", oversized, "--kv-bits", "4", "--max-tokens", "64"],
                            capture_output=True, text=True)
    check(result.returncode and "131072-token model context" in result.stderr, "Expected context overflow")
    results["overflow"] = dict(rejected=True, total=131073)

    for repetitions, name in [(1, "reuse"), (480, "grow")]:
        follow_up = "neutral filler. " * repetitions + "What programming language was requested? One word."
        warm = compare["native"](path, 24, "--kv-bits", "4", "--stop-at-eos", "--follow-up", follow_up)
        turn = warm["follow_up"]
        replay = folder / "conversation.json"
        replay.write_text(json.dumps(turn["prompt_ids"]))
        fresh = compare["native"](replay, 24, "--kv-bits", "4", "--stop-at-eos")
        check(turn["reused_tokens"] >= count and fresh["reused_tokens"] == 0 and turn["token_ids"],
              "Prefix reuse or fresh replay failed")
        check(turn["kv_bits"] == fresh["kv_bits"] == 4, "Wrong cache precision")
        compare["identical"](turn, fresh, len(turn["token_ids"]))
        before, after = warm["kv_allocated_bytes"], turn["kv_allocated_bytes"]
        check(after > before if name == "grow" else after == before, "Unexpected change in cache size")
        results[name] = dict(prior_prompt=count, reused=turn["reused_tokens"], exact_replay=True,
                             answer=turn["text"], bytes_before=before, bytes_after=after)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.output.exists():
        parser.error("Choose a fresh report path")
    with tempfile.TemporaryDirectory() as tmp:
        report = verify(Path(os.environ["OSCILLA_MODEL_DIR"]), Path(tmp))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print("Passed YaRN coding parity, file chat, over-limit rejection, compressed reuse and growth")
