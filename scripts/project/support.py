"""Small, standalone subset of the Qwen reference replay contract.

Identical profile, JSON validation and tokenizer constraints to the frozen
research runner. This directory can travel without earlier experiment files.
"""
import json
import math

PROFILE = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "config.json": "f6a86cac8d4814282861df89eea3ddfe6a80d9e953bb5d1bcf717bd8be030fc2",
    "model.safetensors.index.json": "eb522fa2269e4a958bf625765bccde4a0677895a09eed23cdd8d1760dfc0259c",
    "model-00001-of-00002.safetensors": "5795efcfc7c96fd273e600562e8b111bfcc427415de9001d0a07e70cd99cff19",
    "model-00002-of-00002.safetensors": "7f09c2842d95dff6e0d3ab6328038ba25ab57f515732709a3f1f3951f317f268",
}

class Invalid(ValueError):
    pass


def check(ok, message):
    if not ok:
        raise Invalid(message)


def parse(raw):
    def unique(pairs):
        data = dict(pairs)
        check(len(pairs) == len(data), "duplicate JSON key")
        return data

    def finite(text):
        x = float(text)
        check(math.isfinite(x), "non-finite JSON number")
        return x

    return json.loads(raw, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


def compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fields(record, label, **expected):
    for key, wanted in expected.items():
        check(key in record and compact(record[key]) == compact(wanted), f"{label} {key}")


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def replay_tokenizer(raw):
    from tokenizers import Tokenizer, __version__

    check(__version__ == "0.22.2", "expected tokenizers 0.22.2")
    return Tokenizer.from_str(raw.decode("utf-8"))


helpers = {key: globals()[key] for key in ("Invalid", "check", "fields", "parse", "positive", "compact")}
