"""In-memory-only option on the exact continuation fixture."""
from hashlib import sha256
from pathlib import Path
import json
import runpy

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/"DecodeSwiftCheck"
CHECK=PREVIOUS/"probe.py"
PROBE="9ac41c5075d6b8ee4e59c43531c43ad59a67de3533de144dafab57202cb60096"
PARENT="ae638c4cbc8a5bd5b0e660e792750f4191dd539aa2d8c57effd85b71cc0a29db"
INBOX="Research/ProjectSession/LiveInbox.swift"
OUTPUT="cedf57f3bb146104221102f6a8a5ebd74ce835f3bcfa76f85523b39442af0fd3"


def need(ok):
    if not ok: raise ValueError("unrecognized continuation latch sources or mode")


def dependencies():
    need(CHECK.resolve(strict=True)==CHECK and sha256(CHECK.read_bytes()).hexdigest()==PROBE)
    swift=runpy.run_path(str(CHECK))
    prev=swift["prior"]()
    return swift,prev,prev["authenticated"]()


def rewrite(data):
    text=data.decode()
    def splice(old,new):
        nonlocal text
        need(text.count(old)==1)
        text=text.replace(old,new)

    splice("    private var outer, waiting, child: LiveJob?",'''    private var outer, waiting, child: LiveJob?
    // Owned under this inbox's existing mutex. Only the current outer
    // request can hint or drain. A withdrawn ticket leaves no payload here.
    private enum DrainHint { case vacant, bound(LiveJob), withdrawn }
    private var hint: DrainHint = .vacant''')
    splice("        if waiting === job { waiting = nil }",'''        if waiting === job {
            if case .bound = hint { hint = .withdrawn }
            waiting = nil
        }''')
    splice("            if job.begin == nil { outer = nil }",'''            hint = .vacant
            if job.begin == nil { outer = nil }''')
    splice("            else { waiting = job }",'''            else {
                // Invalid grants still receive denied above. Valid later
                // attempts cannot take another ticket's scheduled drain.
                guard case .vacant = hint else { finish(job, .deferred); return job }
                waiting = job
            }''')
    splice("""    // A hint only. Do not claim a ticket, run callbacks or enter MLX from
    // native decode. The terminal poll claims under the same mutex after
    // all native work has drained, including any outstanding prediction.""",
           """    // Bind the first actionable hint without starting work. Only
    // the terminal poll may claim, after the native command has drained.""")
    splice("            active(job) && outer === job && accepting && !awaitingPrompt && nextEnd == 0 && waiting != nil",
           """            guard active(job), outer === job, accepting, !awaitingPrompt, nextEnd == 0,
                  let item = waiting, item.state == .queued, valid(item.grant)
            else { return false }
            switch hint {
            case .vacant: hint = .bound(item); return true
            case .bound(let original): return original === item
            case .withdrawn: return false
            }""")
    splice("""                guard nextEnd == 0, rows == job.prompt.count else { throw LiveError.boundary }
                accepting = false""",
           """                guard nextEnd == 0, rows == job.prompt.count else { throw LiveError.boundary }
                switch hint {
                case .vacant: break // Ordinary late or direct post-drain pickup.
                case .bound(let original):
                    guard waiting === original else { throw LiveError.boundary }
                case .withdrawn:
                    guard waiting == nil else { throw LiveError.boundary }
                }
                accepting = false
                hint = .vacant""")
    return text.encode()


def transform(raw,*,enabled=False):
    need(type(enabled) is bool)
    _,_,source=dependencies()
    need(source["digest"](raw)==PARENT)
    result=dict(raw)
    if enabled:
        result[INBOX]=rewrite(raw[INBOX])
    need(source["digest"](result)==(OUTPUT if enabled else PARENT))
    return result


def render(*,enabled=False):
    return transform(dependencies()[2]["render"](),enabled=enabled)


if __name__=="__main__":
    original,active=render(),render(enabled=True)
    print(json.dumps(dict(parent=PARENT,overlay=OUTPUT,changed=[p for p in original if original[p]!=active[p]],
                          disabled_by_default=True,launch=False),sort_keys=True))
