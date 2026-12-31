from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import json
import runpy
import unittest

HERE = Path(__file__).resolve().parent
V = runpy.run_path(str(HERE / "order_expiry.py"))
R = V["R"]
Blob, digest, NS = R["Blob"], R["digest"], R["NS"]
start = 1_700_000_000
end = (start + 22_000)*NS
observer, log = "observer-05.ndjson", "outer-05.log"


def row(**kw):
    return json.dumps(kw).encode()+b"\n"


def fixtures():
    first = dict(previous_exit=0, first={"digest":digest(b"previous")})
    prefix = row(at=(start-19)*NS, **first)
    prefix += b"".join(row(at=(start-k)*NS, gpu=11, idle=[80,90]) for k in (12, 7, 3))
    prefix += row(at=start*NS, submitted=True)
    def message(i):
        stamp = datetime.fromtimestamp(start+200*i, timezone.utc)
        return stamp.strftime("%Y-%m-%dT%H:%M:%SZ").encode() + V["WAIT"] + b"\n"
    data = b"".join(message(i) for i in range(110))
    output = prefix + row(at=end, outer_exit=75, launch=False, log=digest(data))
    en = R["Enrollment"]("order", "05", digest(prefix), digest(b"bin"), digest(b"lib"), first, digest(b"lock"))
    files = {observer:Blob(output, (start-20)*NS, end), log:Blob(data, start*NS, end-200*NS),
             "executable":Blob(b"bin", NS, 2*NS), "library":Blob(b"lib", NS, 2*NS)}
    return en, files, dict(process_exit=75, supervisor_sha=en.supervisor_sha, queue_idle=True, live_children=0)


class TestExpiry(unittest.TestCase):
    def test_summary(self):
        e, files, facts = fixtures()
        expected = json.loads((HERE/"order05.json").read_bytes())
        self.assertTrue(R["same"](V["classify"](e, files, **facts), expected))
        self.assertFalse(expected["order_claimed"] or expected["timing_eligible"] or expected["verifier_executed"])
        self.assertIsNone(expected["arithmetic"])

    def test_unresolved(self):
        e, files, facts = fixtures()
        for k, v in [("process_exit",0), ("process_exit",None), ("live_children",False),
                     ("queue_idle",False), ("live_children",1), ("supervisor_sha",digest(b"old"))]:
            with self.assertRaises(ValueError):
                V["classify"](e, files, **{**facts, k:v})
        with self.assertRaises(ValueError):
            V["classify"](replace(e, attempt="04"), files, **facts)

    def test_conflicts(self):
        e, files, facts = fixtures()
        for obj in [dict(files, launch=files[log]), dict(files, err=files[log]), dict(files, load=files[log]),
                    dict(files, library=files["executable"]), {log:files[log]},
                    {**files, observer:replace(files[observer], written=end-1)}]:
            with self.assertRaises(ValueError):
                V["classify"](e, obj, **facts)

    def test_changed_log_even_with_updated_digest(self):
        e, files, facts = fixtures()
        raw = files[log].data
        lines = raw.splitlines(keepends=True)
        for corrupt in [raw[:-1], b"".join(lines[1:]), lines[0]+b"".join(lines[:-1]),
                        raw.replace(V["WAIT"], b" GPU=0 memory_free=92 battery=88", 1)]:
            data = files[observer].data.replace(digest(raw).encode(), digest(corrupt).encode())
            f = {**files, log:replace(files[log], data=corrupt), observer:replace(files[observer], data=data)}
            with self.assertRaises(ValueError):
                V["classify"](e, f, **facts)


if __name__=="__main__":
    unittest.main()
