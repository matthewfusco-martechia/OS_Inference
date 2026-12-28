"""Compare the two orchestration decisions against a real independent sender."""
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
PINS = {
    "LiveInbox": "81e0560d6be96b0061e7724fcaa4887f0d7745a115edbf494d40751938faec5d",
    "InteractiveProducer": "5c89431ef9756bec7bc1536f65492f3f5190a79e929de27f88ea23c06d08c4f1",
}
OLD = "7a7d8a7595ef8c3b08e04f704b8deff55570cacea8b2e718739226e54a00a26f"
FIXED = "7b8c0a13f5c11ba9238369a1e8384397fe417bb20ef0b1e4552a0c06bf6fdf98"


def source(root, pin):
    files = {}
    for name,expected in dict(PINS,InteractiveContract=pin).items():
        raw = (root/"Research/ProjectSession"/f"{name}.swift").read_bytes()
        if sha256(raw).hexdigest()!=expected:
            raise ValueError(f"Different {name} source")
        files[name] = raw.decode()
    host = files["InteractiveContract"]
    pieces = [files["LiveInbox"],files["InteractiveProducer"],(HERE/"Fixture.swift").read_text()]
    # Execute the original direct, disposition and serve code verbatim.
    # The fixture replaces the reader and its model-dependent agent bodies.
    for start,end in (("    @discardableResult\n    private func direct(","loaded"),
                      ("    private func serve(","jobEvidence")):
        a = host.index(start)
        b = host.index(f"    private func {end}(",a)
        pieces.append("extension Fixture {\n"+host[a:b]+"}\n")
    return "\n".join(pieces)


if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="sender-check-") as cache:
        for repo,pin in (("project-before-commit",OLD),("project-sender-fault",FIXED)):
            text = source(HERE.parents[2]/repo,pin)
            flags = ["-DFIXED"] if pin==FIXED else []
            print(repo,flush=True)
            subprocess.run(["swift","-swift-version","6","-module-cache-path",cache,
                            "-DOS_PROJECT_LIVE","-DOS_PROJECT_DYNAMIC","-DOS_PROJECT_INTERACTIVE",
                            "-DOS_PROJECT_RELIABLE",*flags,"-"],input=text,text=True,check=True,timeout=45)
