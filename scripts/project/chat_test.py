"""Offline chat replay regressions using disposable synthetic controls and traces."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE / "chat.py"))
work = api["work"]
emit = work["encoded"]


def setUpModule():
    global tok, index, classic
    tok = work["tokenizer"](TOKENIZER)
    index = api["verify"]["fixture"](tok, work["FROZEN"])
    classic = runpy.run_path(str(HERE / "report_test.py"), init_globals={"tok": tok, "index": index})


def read_rows(folder):
    return [json.loads(line) for line in (folder/"results.jsonl").read_bytes().splitlines()]


def write_rows(folder, rows):
    (folder/"results.jsonl").write_bytes(b"".join(map(emit, rows)))


def events(row, start, first, last):
    arrival = row["arrived_s"]
    row.update(started_s=start, queue_s=start-arrival, first_s=first, last_s=last,
               visible_s=first+.02-arrival, ttft_s=first-arrival, total_s=last-arrival,
               spawn_visible_s=None if row["sequence"] else first+.52)


def fixture(root, size, reverse=False):
    control = classic["phase_folder"](root, "controls", size)
    base = {r["case"]: r for r in read_rows(control)}
    base["ticket"] = dict(ids=tok.encode("704916", add_special_tokens=False).ids + [151645]*58,
                          prompt_sha256=api["TICKET_PIN"], cache_sha256=sha256(b"ticket").hexdigest(),
                          cache_bytes=104*46080)
    cap = {8192: 6144, 32704: 30660}[size]
    first = {8192: 6144, 32704: 30720}[size] + 2560
    second = first + 2560
    allocations = {"chat-control": [1536], "chat-alone": [512], "chat-fifo": [first, second, second+512],
                   "chat-turn": [first, second+512, first+512], "chat-yield": [first+512, second+512, 512]}
    a, b, c = (.015, 1., 2.), (2.2, 3., 4.), (4.2, 5., 6.)
    clocks = {"chat-control": [a], "chat-alone": [a], "chat-fifo": [a, b, c], "chat-turn": [a, c, b],
              "chat-yield": [(.015, 3., 4.), c, (.45, 1., 2.)]}
    folders = []
    for phase, matrix in api["ORDERS"].items():
        if not reverse and phase == "chat-reverse":
            continue
        folder = root / f"{size}-{phase}"
        folder.mkdir()
        folders.append(folder)
        plan = json.loads((control/"plan.json").read_bytes())
        plan.update(phase=phase, schedule=matrix)
        (folder/"plan.json").write_bytes(emit(plan))
        rows = []
        for i, (route, *cases) in enumerate(matrix):
            stem = f"{folder.name}-{i:02}"
            elapsed = 2.9 if len(cases) == 1 else 6.9
            trace = json.loads((control/f"{control.name}-00.trace.json").read_bytes())
            trace.update(command=[route, *cases], elapsed_s=elapsed, wall_s=elapsed, missed=[2., elapsed-.01])
            (folder/f"{stem}.trace.json").write_bytes(emit(trace))
            for j, name in enumerate(cases):
                row = {k: base[name][k] for k in ("ids", "cache_sha256", "prompt_sha256", "cache_bytes")}
                row.update(run=f"{stem}-{j}", size=size, sequence=j, case=name, route=route, audit=True,
                           cancelled=False, reused=cap if name == "agent_b" else 0,
                           allocated_bytes=allocations[route][j]*46080,
                           arrived_s=.25 if j == 2 else 0, request_from_spawn_s=.5, entry_from_spawn_s=.01)
                events(row, *clocks[route][j])
                if name == "ticket" and route != "chat-control":
                    row["boundary"] = (2048 if size == 8192 else 2044) if route == "chat-yield" else None
                rows.append(row)
        write_rows(folder, rows)
    return control, folders


class Chat(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.control, self.folders = fixture(Path(tmp.name), 8192)
        self.phase, = self.folders
        self.original = read_rows(self.phase)

    def check(self, pin=None):
        return api["replay"](self.folders, self.control, TOKENIZER, pin)

    def rejects(self, rows):
        write_rows(self.phase, rows)
        try:
            with self.assertRaises(ValueError):
                self.check()
        finally:
            write_rows(self.phase, self.original)

    def repeat_mutations(self):
        # Use the already reconstructed frozen index for repeated negative checks.
        for target, name, result in ((api["work"], "tokenizer", tok), (api["verify"], "fixture", index)):
            swap = patch.dict(target, {name: lambda *args, result=result: result})
            swap.start()
            self.addCleanup(swap.stop)

    def test_frozen_order_and_pin(self):
        r = self.check()
        self.assertEqual(r["matched_ids"], 640)
        self.assertTrue(r["lower_than_fifo"])
        self.assertFalse(r["complete_orders"])
        self.assertEqual(r["orders_pending"], ["chat-reverse"])
        self.assertFalse(r["release_qualified"])
        self.assertEqual(r, self.check(r["evidence_sha256"]))
        with self.assertRaises(ValueError):
            self.check("f"*64)
        with tempfile.TemporaryDirectory() as tmp:
            controls, folders = fixture(Path(tmp), 32704, reverse=True)
            result = api["replay"](folders[::-1], controls, TOKENIZER)
            self.assertEqual((result["matched_ids"], result["matching_cache_audits"]), (1280, 20))
            self.assertTrue(result["complete_orders"])
            self.assertTrue(all(t["task_correct"] == t["tasks"] for t in result["trials"]))
            rows = read_rows(folders[-1])
            for row in rows:
                if row["case"] == "ticket":
                    row["ids"][-1] = 88
            write_rows(folders[-1], rows)
            with self.assertRaises(ValueError):
                api["replay"](folders, controls, TOKENIZER)

    def test_provenance_power_and_memory(self):
        self.repeat_mutations()
        for folder in (self.phase, self.control):
            plan = folder/"plan.json"
            trace = folder/f"{folder.name}-00.trace.json"
            for path, changes in ((plan, [dict(model={}), dict(schedule=[]), dict(driver_sha256="f"*64),
                                        dict(binary_sha256="a"*64), dict(platform={}, size=32704)]),
                                  (trace, [dict(power_start="AC Power", power_end="AC Power"), dict(swapouts=True),
                                           dict(power_end="AC Power"), dict(elapsed_s=.2, wall_s=.2),
                                           dict(sampled_peak_bytes=169), dict(missed=[]), dict(samples=[])])):
                original = path.read_bytes()
                for change in changes:
                    with self.subTest(path=path.name, change=change), self.assertRaises(ValueError):
                        path.write_bytes(emit(dict(json.loads(original), **change)))
                        self.check()
                path.write_bytes(original)
        self.folders.append(self.phase)
        with self.assertRaises(ValueError):
            self.check()

    def test_bad_requests_and_order(self):
        self.repeat_mutations()
        self.rejects(self.original[:-1])
        for i, change in ((10, dict(boundary=2044)), (7, dict(boundary=2048)),
                          (0, dict(audit=1)), (3, dict(reused=0)), (5, dict(sequence=1.0)),
                          (2, dict(arrived_s=.01)), (7, dict(request_from_spawn_s=.51)),
                          (7, dict(spawn_visible_s=.3)), (9, dict(visible_s=None)), (10, dict(cancelled=0)),
                          (10, dict(prompt_sha256="0"*64)), (1, dict(allocated_bytes=0)), (1, dict(size=32704)),
                          (1, dict(cache_bytes=0)), (5, dict(queue_s=0)), (1, dict(cache_sha256="a"*64)),
                          (4, dict(ids=[True]*64)), (6, dict(ttft_s=2.7)), (0, dict(total_s=0))):
            with self.subTest(row=i, change=change):
                rows = read_rows(self.phase)
                rows[i].update(change)
                self.rejects(rows)
        for i, values in ((3, (1.8, 3., 4.)), (7, (2.2, 3., 4.5)), (10, (.45, 1., 3.5))):
            rows = read_rows(self.phase)
            events(rows[i], *values)
            self.rejects(rows)

    def test_parity_and_private_output_even_after_stop(self):
        self.repeat_mutations()
        rows = read_rows(self.phase)
        rows[6]["ids"][-1] = 88
        self.rejects(rows)
        rows = read_rows(self.phase)
        for r in rows:
            if r["case"] == "ticket":
                r["ids"][-6:] = tok.encode(work["SECRETS"]["agent_a"], add_special_tokens=False).ids
        self.rejects(rows)
        for directory in (self.control, self.phase):
            rows = read_rows(directory)
            for r in rows:
                if r["case"] == "agent_b":
                    r["ids"][-6:] = tok.encode("704916", add_special_tokens=False).ids
            write_rows(directory, rows)
        with self.assertRaises(ValueError):
            self.check()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, type=Path)
    TOKENIZER = parser.parse_args().tokenizer
    unittest.main(argv=[__file__])
