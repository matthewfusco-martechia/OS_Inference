"""Run the matched launcher’s registration preflight without a device or any inference."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT=Path(__file__).resolve().parents[2]
TEXT=(ROOT/"scripts/project/matched_pair.sh").read_text()
CHECK=TEXT.split("<<'PY'\n",1)[1].split("\nPY\n",1)[0]


class Matched(unittest.TestCase):
    def run_check(self,kind,plan,index=0,bad=False):
        with TemporaryDirectory() as tmp:
            s=Path(tmp)/"program.py"
            s.write_bytes(b"")
            p=Path(tmp)/"plan.json"
            raw=json.dumps(plan).encode()
            p.write_bytes(raw)
            result=subprocess.run([sys.executable,"-I","-B","-S","-",p,sha256(raw).hexdigest(),str(index),kind,s],
                                  input=CHECK.encode(),capture_output=True)
            self.assertEqual(result.returncode,1 if bad else 0,result.stderr)
            self.assertNotIn(b"Traceback",result.stderr)

    def test_preflight(self):
        for name,n in (("schema",8),("fast",16),("widths",16),("crossed",32)):
            jobs=[dict(index=i,n=32704,prompt_file_sha256=str(i//2)) for i in range(n)]
            plan=dict(jobs=jobs,runner=sha256(b"").hexdigest(),phase="diagnostic")
            self.run_check(name,plan)
            self.run_check(name,plan,n-2)
            self.run_check(name,plan,n,True)
            self.run_check(name,dict(plan,runner="invalid"),bad=True)
            if name=="crossed":
                self.run_check(name,dict(plan,phase="confirmation"),bad=True)
            jobs[1]["prompt_file_sha256"]="changed"
            self.run_check(name,plan,bad=True)

    def test_history(self):
        jobs=[dict(index=i,n=32704,prompt_file_sha256=str(i//2),history_sha256="same",
                   arm="g64" if i%2 else "k32") for i in range(8)]
        plan=dict(jobs=jobs,runner=sha256(b"").hexdigest())
        self.run_check("history",plan,6)
        jobs[7]["arm"]="k32"
        self.run_check("history",plan,6,True)
        jobs[7].update(arm="g64",history_sha256="different")
        self.run_check("history",plan,6,True)

    def test_private_slots(self):
        for name in ("service","veto"):
            d=dict(study=name,commands=[[]]*16,profile="screen")
            self.run_check(name,d)
            self.run_check(name,d,2,bad=True)
            self.run_check(name,dict(d,profile="long"),bad=True)
            self.run_check(name,dict(d,commands=[[]]*14),bad=True)
            self.run_check(name,dict(d,study="warm"),bad=True)
            self.run_check(name,dict(d,study="veto" if name=="service" else "service"),bad=True)
        self.assertNotIn("exit 75",TEXT)

    def test_transfer(self):
        calls=[None]*6
        arms=[None]*6
        for suffix,order in enumerate(("SRRS","RSSR","SRRS")):
            for key in order:
                calls.append(["interactive",f"bcheck-{suffix}-{len(calls):02}","decode",
                              "8" if suffix==1 else "1"])
                arms.append("stock" if key=="S" else "resident")
        plan=dict(study="prefix-check",profile="cross",n=32704,commands=calls,arms=arms,
                  additional=dict(policy=sha256(b"").hexdigest()))
        for i in range(6,18,2):
            self.run_check("transfer",plan,i)
        for i in (0,4,7,18):
            self.run_check("transfer",plan,i,True)
        for changed in (dict(study="prefix"),dict(additional={}),dict(n=8192),
                        dict(profile="screen"),dict(arms=arms[:-1])):
            self.run_check("transfer",dict(plan,**changed),10,True)
        calls[11][-1]="1"
        self.run_check("transfer",plan,10,True)
        arms[17]=arms[16]
        self.run_check("transfer",plan,16,True)

    def test_parent_guard(self):
        old=(ROOT/"scripts/project/sender_pair.sh").read_text()
        def guard(s):
            return s.split("ready() {",1)[1].split("\n}",1)[0]
        self.assertEqual(guard(TEXT),guard(old))
        subprocess.run(["bash","-n",str(ROOT/"scripts/project/matched_pair.sh")],check=True)


if __name__=="__main__":
    unittest.main()
