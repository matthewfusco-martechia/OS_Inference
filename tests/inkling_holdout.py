"""Prepare new prompts and score only visible answers after an exact token comparison."""

import argparse
import json
import os
from pathlib import Path
import sys

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from inkling_ask import answer, prepare
from inkling_results import summarize


def examples():
    catalog = "\n".join(f"Item {i} has code {(839 * i + 41) % 10007:04d}." for i in range(150))
    return [
        ("warm", "Reply with the letter B.", "B"),
        (
            "inventory",
            "There are 14 cartons of 18 bolts. We use 37 bolts. How many remain? Reply with digits only.",
            "215",
        ),
        (
            "python",
            'What does this Python expression evaluate to? Reply with only the resulting string without quotes. "planet"[1::2]',
            "lnt",
        ),
        (
            "calendar",
            "The first Tuesday of a month falls on the 5th. On which date is the fourth Tuesday? Return just the number.",
            "26",
        ),
        (
            "spanish",
            "Escribe en cifras el número tres mil cuarenta y dos. Devuelve solo los dígitos, sin separador.",
            "3042",
        ),
        (
            "extract",
            "Return only the codes beginning with R, comma-separated with no spaces and in original order. P2 R7 X5 R3 R9",
            "R7,R3,R9",
        ),
        (
            "logic",
            "Asha arrived before Ben. Cam arrived after Ben but before Di. Who was third? Reply with just the name.",
            "Cam",
        ),
        (
            "brackets",
            "Complete the following open brackets with the shortest possible closing sequence. Return only those closing symbols. {([(",
            ")])}",
        ),
        (
            "clock",
            "A meeting starts at 23:47 and lasts 38 minutes. Give its end time in 24-hour HH:MM format with nothing else.",
            "00:25",
        ),
        (
            "sql",
            "Which SQL aggregate counts the rows of a table including nulls? Answer with only the function call in uppercase, using *.",
            "COUNT(*)",
        ),
        (
            "lookup",
            catalog + "\nWhat code is assigned to Item 63? Reply only with the four digits.",
            f"{(839 * 63 + 41) % 10007:04d}",
        ),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--score", type=Path, help="Results folder of a fresh mlx-first trial")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(Path(os.environ["OSCILLA_MODEL_DIR"]) / "tokenizer.json"))
    tasks = [
        dict(name=name, ids=prepare(tokenizer, prompt), limit=384) for name, prompt, _ in examples()
    ]
    if not args.score:
        with args.suite.open("x") as f:
            json.dump(tasks, f)
        return
    if tasks != json.loads(args.suite.read_text()):
        raise ValueError("holdout prompts differ")
    ref = args.score / "0-mlx.jsonl"
    results = summarize(args.score, args.suite, ref)
    if len(results["profiles"]) < 2:
        raise ValueError("expected MLX and at least one checked native profile")
    # All profiles have already passed exact per-token checks including stops.
    actual = {}
    for line in ref.read_text().splitlines():
        if line.startswith("{"):
            row = json.loads(line)
            try:
                actual[row["name"]] = answer(tokenizer, row["tokens"]).strip()
            except ValueError:
                actual[row["name"]] = None
    results["visible_answers"] = {
        name: dict(actual=actual[name], expected=gold, correct=actual[name] == gold)
        for name, _, gold in examples()[1:]
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
