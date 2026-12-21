"""Regenerate the two frozen public-text probes with the Qwen3 tokenizer (tokenizers 0.22.2)."""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent


def make_prompt(tokenizer, words, length):
    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    intro = ids("<|im_start|>user\nThis archive contains three station records among dictionary entries. "
                "Read the station records and ignore the dictionary entries.\n")
    start = ids("\n[Station North] cargo = cobalt\n")
    middle = ids("\n[Station Central] cargo = amber\n")
    end = ids("\n[Station South] cargo = jade\n")
    question = ids("\nList the cargo at North, Central, and South, in that order. "
                   "Reply with only three lowercase words separated by spaces."
                   "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    slots = length - sum(map(len, [intro, start, middle, end, question]))
    text = ids("\n".join(words))
    # Keep records near 5%, 50%, and 95%. Filler is plain ASCII dictionary text.
    a, b, c = slots // 20, slots // 2, slots * 19 // 20
    result = intro + text[:a] + start + text[a:b] + middle + text[b:c] + end + text[c:slots] + question
    assert len(result) == length
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--dictionary", type=Path, default=Path("/usr/share/dict/web2"))
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    words = [w for w in args.dictionary.read_text().splitlines()
             if w.isascii() and w.isalpha() and w.islower() and 5 <= len(w) <= 12][:15000]
    for k in (16, 32):
        tokens = make_prompt(tok, words, k * 1024)
        (HERE / f"context_{k}k.qwen3.ids.json").write_text(json.dumps(tokens, separators=(",", ":")) + "\n")
