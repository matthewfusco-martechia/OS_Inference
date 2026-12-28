"""Synthetic offline checks for the isolated decode study. No tokenizer package required."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


HERE = Path(__file__).parent
api = runpy.run_path(str(HERE/"decode_chat.py"))
work, verify = api["work"], api["verify"]
index = {(c["size"], c["name"]): c for c in json.loads(work["FROZEN"].read_bytes())["cases"]}


class Tokens:
    def encode(self, text, add_special_tokens):
        if text == api["ref"]["TICKET"]:
            return SimpleNamespace(ids=[151644,872,198,2195,331,567,6236,13,3017,869,11727,1372,374,220,
                                        22,15,19,24,16,21,13,17841,1172,448,279,4743,18509,315,847,11727,
                                        1372,13,151645,198,151644,77091,198,151667,271,151668,271])
        return SimpleNamespace(ids=list(text.encode()))

    def decode(self, values, skip_special_tokens):
        return "".join(chr(v) for v in values if v < 128)


fixtures = runpy.run_path(str(HERE/"report_test.py"), init_globals={"tok":Tokens(), "index":index})
binary = fixtures["PROBE"]


def dataset():
    fresh, traces = fixtures["synthetic"](8192, "controls")
    controls = {v["case"]:v for v in fresh}
    commands = api["SCHEDULE"]
    plan = dict(phase="decode", size=8192, platform=api["classic"]["HOST"], driver_sha256=api["ref"]["DRIVER"],
                schedule=deepcopy(commands), binary_sha256=binary, model=work["prior"]["PROFILE"],
                manifest_sha256=verify["MANIFEST_PIN"], cache_policy="warm files, new process for each command")
    files, rows = {"plan.json": plan}, []
    for i, spec in enumerate(commands):
        stem = f"8192-decode-{i:02}"
        files[stem+".trace.json"] = dict(deepcopy(traces[0]), command=spec, elapsed_s=11, wall_s=11,
                                         power_start="AC Power", power_end="AC Power")
        route = spec[0]
        if route == "fresh":
            rows.append(dict(controls[spec[1]], run=stem+"-0"))
            continue
        serial, retry = route == "chat-decode-serial", route == "chat-decode-cancel"
        solo = len(spec) == 2
        ordinal = 8 if spec[-1]=="at-8/ticket" else 20
        for j, arg in enumerate(spec[1:]):
            name = arg.split("/")[-1]
            cancel = name == "cancelled_ticket"
            r = dict(run=f"{stem}-{j}", sequence=j, case=name, size=8192, audit=True, route=route,
                     cancelled=cancel, reused=0, entry_from_spawn_s=.04, request_from_spawn_s=.5)
            arrival = 0
            if name.startswith("agent"):
                r.update({key:controls[name][key] for key in ("prompt_sha256", "ids", "cache_sha256", "cache_bytes")})
                if name == "agent_a":
                    start, end = .1, 5 if serial else 6
                    r[f"ordinal_{ordinal}_s"] = 2
                    r.update(paused_bytes=0 if serial else 401080320, yielded=not serial, resumed=not serial,
                             first_stop_ordinal=28, first_stop_s=3 if serial else 5, resume_s=None if serial else 4,
                             allocated_bytes=(8704 if serial else 9216)*46080)
                else:
                    start, end = 7, 9
                    r.update(reused=6144, allocated_bytes=11776*46080)
            else:
                start, end = (.1, 1) if solo else ((5.25, 6.75) if serial else (2.5, 3.5))
                if not solo:
                    arrival = 2
                    r.update(arrival_ordinal=ordinal, served_ordinal=64 if serial else ordinal)
                if route != "chat-control":
                    r.update(boundary=None)
                r.update(prompt_sha256=api["ref"]["TICKET_PIN"], ids=list(b"704916")+[151645]*58)
                if retry and cancel:
                    start, end = 2, 2.4
                    r.update(ids=r["ids"][:4], preserved=True, allocated_bytes=0, cache_bytes=0)
                else:
                    pitch = 1536 if route == "chat-control" else (9216 if serial else 512)
                    r.update(allocated_bytes=pitch*46080, cache_bytes=104*46080,
                             cache_sha256=sha256(b"fake ticket").hexdigest())
            visible = start + .2 - arrival
            rows.append(dict(r, arrived_s=arrival, started_s=start, queue_s=start-arrival, first_s=start+.1,
                             last_s=end, visible_s=visible, spawn_visible_s=.5+visible if j == 0 else None,
                             ttft_s=start+.1-arrival, total_s=end-arrival))
    return files, rows


def replay(files, rows, pin=None):
    with tempfile.TemporaryDirectory() as tmp, patch.dict(work, tokenizer=lambda _: Tokens()), \
            patch.dict(verify, fixture=lambda *_: index):
        folder = Path(tmp)/"8192-decode"
        folder.mkdir()
        for name, value in files.items():
            (folder/name).write_bytes(work["encoded"](value))
        (folder/"results.jsonl").write_bytes(b"".join(map(work["encoded"], rows)))
        return api["replay"](folder, binary, None, pin)


class Replay(unittest.TestCase):
    def test_full(self):
        self.assertEqual(sha256(work["encoded"](api["SCHEDULE"])).hexdigest(),
                         "3be39360b4bfcd58f0e5b93745964a04df39f967777612ef156a3ad4e33c6d45")
        d = replay(*dataset())
        self.assertEqual((d["matching_caches"], d["matched_ids"], d["cancelled_prefix_ids"]), (16, 1024, 4))
        self.assertEqual([p["ordinal"] for p in d["pairs"]], [8, 20])
        self.assertEqual(d["pairs"][0]["serial_arrival_to_a_stop_s"], 1)
        self.assertEqual(d["pairs"][0]["serial_forced_tail_s"], 2)
        self.assertEqual(d["pairs"][0]["serial_last_to_service_s"], .25)
        self.assertAlmostEqual(d["trials"][-1]["visible_s"], .7)
        self.assertFalse(d["release_qualified"])
        self.assertEqual(replay(*dataset(), pin=d["evidence_sha256"]), d)

    def test_events(self):
        for i, changes in [(4, dict(ordinal_8_s=4)), (6, dict(served_ordinal=8)), (7, dict(resumed=False)),
                           (7, dict(resume_s=3)), (7, dict(first_stop_ordinal=29)), (7, dict(paused_bytes=0)),
                           (8, dict(reused=8192)), (9, dict(visible_s=.1)), (10, dict(first_stop_s=1.8)),
                           (12, dict(cache_sha256="1"*64)), (16, dict(yielded=False)), (18, dict(preserved=False)),
                           (18, dict(cache_bytes=1)), (18, dict(ids=list(b"7041"))), (19, dict(arrived_s=2.4))]:
            files, rows = dataset()
            rows[i].update(changes)
            with self.subTest(i=i, changes=changes), self.assertRaises(ValueError):
                replay(files, rows)

    def test_coverage_and_privacy(self):
        files, rows = dataset()
        with self.assertRaises(ValueError):
            replay(files, rows[:-1])
        for field,value in (("swapouts",1), ("power_end","Battery Power"), ("sampled_peak_bytes",180)):
            broken = deepcopy(files)
            broken["8192-decode-06.trace.json"][field] = value
            with self.assertRaises(ValueError):
                replay(broken, rows)
        broken = deepcopy(rows)
        broken[9]["ids"][-1] = 22
        with self.assertRaises(ValueError):
            replay(files, broken)
        for r in rows:
            if r["case"] == "agent_b":
                r["ids"][-6:] = list(b"704916")
        with self.assertRaisesRegex(ValueError, "another session"):
            replay(files, rows)


if __name__ == "__main__":
    unittest.main()
