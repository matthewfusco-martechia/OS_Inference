"""Render the isolated one-reader gate in memory. No compiler, launcher or live settings."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
NATIVE="348c97fe2972419aa1ad33ed8cd2d78eee13301ddcaaf281cbf0ea26148d9dea"
STAGED="775b2d672d9f65c92e3cd502e117f592451d5c59b14d2d558afdc5ddada6bde7"
HOST="Research/ProjectSession/"
KIT="Apps/BaselineBench/Sources/OscillaSessionKit/"
BUILD="scripts/project/build.sh"


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def inventory(files):
    return digest((json.dumps({k:digest(v) for k,v in files.items()},
                               separators=(",",":"),sort_keys=True)+"\n").encode())


def read(root):
    files={BUILD:(root/BUILD).read_bytes()}
    for name in ("Sources/OscillaEngine",HOST,KIT):
        for f in (root/name).rglob("*"):
            check(not f.is_symlink(),"linked source")
            if f.is_file() and f.suffix in {".h",".hpp",".cpp",".mm",".swift",".metal"}:
                files[f.relative_to(root).as_posix()]=f.read_bytes()
    check((root/BUILD).resolve()==root/BUILD,"linked script")
    return files


def transform(parent):
    check(inventory(parent)==NATIVE,"unreviewed native input")
    files=dict(parent)
    def edit(name,a,b):
        src=files[name].decode()
        check(src.count(a)==1,"source mismatch "+name)
        files[name]=src.replace(a,b).encode()

    edit(BUILD,"umask 077",'''umask 077
[[ "$#" == 3 && "$2" == tail && "$3" == warm ]] || exit 64''')
    edit(HOST+"Probe.swift","        _ = try WarmMode.selection.get()",'''        guard try WarmMode.selection.get() == .one,
              CommandLine.arguments.count == 7, CommandLine.arguments[2] == "32704",
              CommandLine.arguments[3] == "interactive",
              (CommandLine.arguments[5] == "alone" && CommandLine.arguments[6] == "0") ||
              (CommandLine.arguments[5] == "decode" && ["8","16"].contains(CommandLine.arguments[6])),
              ["control","notify"].contains(tailVariant)
        else { throw LiveError.boundary }''')
    inbox=HOST+"LiveInbox.swift"
    edit(inbox,"    fileprivate var state: LiveStatus = .queued","""    fileprivate var subscription: TailSubscription?
    fileprivate var state: LiveStatus = .queued""")
    edit(inbox,"        if outer === job {\n            accepting = false",
         "        if outer === job {\n            job.subscription?.signal()\n            accepting = false")
    edit(inbox,"            grants.removeValue(forKey: grant.slot)","""            if outer?.subscription?.grant === grant { outer?.subscription?.signal() }
            grants.removeValue(forKey: grant.slot)""")
    edit(inbox,"            else { waiting = job }","""            else {
                waiting = job
                if outer?.subscription?.grant === grant { outer?.subscription?.signal() }
            }""")
    offer=(HERE/"Offer.swift.in").read_bytes()
    files[inbox]+=b"\n#if OS_PROJECT_WARM\n"+offer+b"#endif\n"

    # Request hook runs only after the token sink has returned. Both arms
    # retain the same checkpoint, command ring and terminal admission.
    edit(KIT+"ProjectReader.swift","                pass.inbox.pendingForDrain(job) && trace.request(ordinal)",
         """                if agent == 0 && tailVariant == "notify" && trace.ring.depth == 1 {
                    do {
                        let hint = try pass.inbox.awaitOffer(job, ordinal: ordinal, depth: trace.ring.depth)
                        try checkpoint()
                        return hint && trace.request(ordinal)
                    } catch {
                        stopped = error
                        return trace.request(ordinal)
                    }
                }
                return pass.inbox.pendingForDrain(job) && trace.request(ordinal)""")

    contract=HOST+"InteractiveContract.swift"
    edit(contract,"    private func agent(_ slot: Int) throws {",
         "    private func agent(_ slot: Int, subscriber: LiveSender? = nil) throws {")
    edit(contract,"        jobs[slot] = job","""        if let subscriber {
            do { try inbox.subscribe(subscriber, to: job) }
            catch { inbox.release(job, fallback: .failed); throw error }
        }
        jobs[slot] = job""")
    edit(contract,"            return try serve(producer)","            return try serve(producer, sender)")
    edit(contract,"    private func serve(_ producer: InteractiveProducer) throws -> (InteractiveReply, String) {\n        try agent(0)",
         """    private func serve(_ producer: InteractiveProducer, _ sender: LiveSender) throws -> (InteractiveReply, String) {
        try agent(0, subscriber: tailVariant == "notify" ? sender : nil)""")
    edit(contract,"                decoders.append(try trace.ring.evidence(slot: slot))",
         """                guard let job = jobs[slot] else { throw LiveError.unbound }
                var d = try trace.ring.evidence(slot: slot)
                d["offers"] = try inbox.offerTrace(job)
                decoders.append(d)""")
    warm=HOST+"WarmControl.swift"
    edit(warm,"struct WarmControl {",'''let tailVariant = ProcessInfo.processInfo.environment["OS_CHAT_TAIL"] ?? ""

struct WarmControl {''')
    edit(warm,'        var line = Data("PROJECT_WARM ".utf8)\n        line.append(try JSONSerialization.data(withJSONObject: report,',
         '''        var measured = report
        measured["variant"] = tailVariant
        var line = Data("PROJECT_CHAT_TAIL ".utf8)
        line.append(try JSONSerialization.data(withJSONObject: measured,''')
    return files


def render():
    files=transform(read(ROOT))
    check(inventory(files)==STAGED,"overlay drift")
    return files


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,help="new isolated slot, operator only")
    out=p.parse_args().out
    files=render()
    if out:
        out=out.absolute()
        check(out==out.resolve() and not out.exists() and not out.is_symlink(),"new destination required")
        out.mkdir(mode=0o700)
        for name,raw in files.items():
            target=out/name
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("xb") as f:
                f.write(raw)
        check(inventory(read(out))==STAGED,"materialization drift")
    print(json.dumps(dict(input=NATIVE,generated=STAGED,source_count=len(files),
                           gate_sha256=digest((HERE/"Offer.swift.in").read_bytes())),sort_keys=True))
