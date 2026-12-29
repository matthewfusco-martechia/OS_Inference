"""One fresh AC-02 comparison slot. Import API only. No CLI issues authority."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import time

HERE = Path(__file__).resolve().parent
R = HERE.parent
S = R.parent/"scripts"
GEN = R/"ProjectRouteEvidence/generate.py"
EVIDENCE = GEN.with_name("Evidence.h")
AC = R/"ProjectAC/controls.py"
IDLE = AC.with_name("idle.py")
DRIVER = HERE/"driver.py"
NATIVE = HERE/"native.py"
KEY = "device reader profile lease generation ledger request route".split()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def canonical(item):
    return json.dumps(item,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def digest(item):
    return sha256(canonical(item)).hexdigest()


def pin(path, expected):
    require(path.resolve()==path and sha256(path.read_bytes()).hexdigest()==expected,
            "changed source " + path.name)


def setup():
    """One-time immutable inputs, as in a registered host. No model access."""
    for p,h in {
        DRIVER: "cb738bfd14c554a28098385d4bef49093795d713b521bc0a2f068735e04dc1e7",
        GEN: "5472199032c22f246dac5ece2850916c9c99d3e2671db8e8e010a4c38fb34c9a",
        EVIDENCE: "28520f8f2b04b149c90ed10c53a32b9b552c69bfc36c4483b8e4984db4de11c6",
        NATIVE: "122ca4cc888a26cd45cb3af8c2824a81239fde56aec129a47ca9872a5b150b7e",
        AC: "78cb2bc27ce3fbefcfacff5ed04b55594236f05dfcdcdfb3f1b35b8f2ff03dcc",
        IDLE: "eb418247402ef15738f6841f87375ab4302fee2f164a7af4a3efa5648f8d9c53",
        S/"project/registration.py":"e09097d6a27af97a0d775d0d2e27ab06fe36458e798ee0970708f0b0455516e5",
    }.items():
        pin(p,h)
    g = runpy.run_path(str(GEN))
    args = g["L"]["inputs"]()
    rows = g["profiles"](*args)
    require(g["render"](rows)==EVIDENCE.read_bytes(), "different route observations")
    plan, entries = args[0],args[2]
    for k,h in plan["scripts"].items():
        pin(S/"first_read"/k,h)
    for k,h in plan["parent_files"].items():
        pin(S/k,h)
    c = runpy.run_path(str(AC))
    require(c["encode"](c["plan"]()) == c["encode"](plan), "launcher drift")
    refs = c["v"]["archive"]()[1]
    previous = (0,0)
    for name in plan["schedule"]:
        previous = c["verify_one"](name,entries[name],plan,refs,previous)
    return dict(plan=plan, entries=entries, driver=runpy.run_path(str(DRIVER)),profiles={p["n"]:p for p in rows},
                refs=refs, c=c, g=g, policy=runpy.run_path(str(NATIVE))["policy"])


def prepare(data, index):
    plan = data["plan"]
    require(type(index) is int and 0<=index<len(plan["schedule"]), "slot")
    name = plan["schedule"][index]
    task,arm,size,spec,label = data["c"]["decode"](name,plan)
    require(task in ("dictionary","logbook"), "diagnostic binary needs separate authorization")
    p = data["profiles"][int(size)]
    audit = data["entries"][f"audit-{arm}-{size}-0"]["row"] if task=="dictionary" else None
    ticket = dict(slot=index, name=name, target="selected" if arm=="current" else "control",
                  n=p["n"],width=p["width"],out=64,page=16384,ram=p["ramBytes"],
                  host=p["host"],power=p["power"],checkpoint=p["checkpoint"],tokenizer=p["tokenizer"],
                  execution=p["execution"],plan=p["plan"],prompt=p[task][0],reused=0,
                  cache_bits=4,cache_group=64,allocated=p["allocatedKV"],
                  original=p["original"][2],current=p["current"][2])
    require(digest(spec)==ticket[arm], "variant config")
    return dict(ticket=ticket,spec=spec,label=label,arm=arm,
                archived_dictionary_state=None if not audit else
                dict(audit_binary=audit["binary_sha256"],active_bytes=audit["active_bytes"],
                     cache_sha256=audit["cache_sha256"]))


def observe(data, job, record, expected, at, dispatch, key):
    """Apply the original verifier to the entire row, plus explicit identity checks."""
    t,arm = job["ticket"],job["arm"]
    row = record["row"]
    data["c"]["verify_one"](t["name"],record,data["plan"],data["refs"],(0,0))
    item = dict(job["spec"],binary=row["binary_sha256"],settings=row["settings"],headers=row["headers"])
    require(canonical(item)==canonical(job["spec"]) and row["cache_allocated_bytes"]==t["allocated"]
            and row["ram_bytes"]==t["ram"] and row["cache_bits"]==4 and row["reused_tokens"]==0
            and row["prompt_sha256"]==t["prompt"] and row["peak_gib"]*2**30<=expected["process"],
            "mismatched observation or exceeded process allowance")
    elapsed = data["g"]["ns"](row["ttft_s"])
    # Synthetic origin for native audit. This checks identity and the relative
    # delta only. The child does not report a host-epoch first-token timestamp.
    return dict(**key,alt=arm=="current",build=item["build"],binary=item["binary"],
                config=digest(item),prompt=row["prompt_sha256"],predictions=row["tokens_sha256"],
                marker=digest(row["marker"]) if row["marker"] else "",kv=row["cache_allocated_bytes"],
                reuse=row["reused_tokens"],tokens=len(row["token_ids"]),admitted=at,
                start=dispatch,first=dispatch+elapsed)


def observation(row):
    return {k:row.get(k) for k in ("binary_sha256","arm","settings","marker","prompt_sha256",
            "cache_allocated_bytes","cache_bits","reused_tokens","first_text_s","ttft_s",
            "token_ids","tokens_sha256","correct_positions","exact_answer","peak_gib","swapouts_pages",
            "cache_sha256","active_bytes")}


def attempt(data, policy, index, *, opt_in=False, owner=None, driver=None,
            now=time.monotonic_ns):
    """One slot, one reservation. Never start an automatic fallback or a retry.

    owner is an independently trusted, serialized host. It holds two alternative
    bounds through drain, but authorizes exactly one immutable ticket and one
    native launch. No command line, archive or prompt can provide this object.
    """
    start = now()
    r = dict(schema=1,slot=index,release=False,live_eligible=False,action="ExistingPolicy",
             status="handoff",reason=None,chosen=None,observed=None,spawn_attempts=0,
             accepted_predictions=False,host_start_ns=start,host_dispatch_ns=None,
             first_host_ns=None)
    phase = "slot"
    try:
        job = prepare(data,index)
        t,arm = job["ticket"],job["arm"]
        r.update(request=t,archived_dictionary_state=job["archived_dictionary_state"])
        if opt_in is not True or owner is None:
            r["reason"] = "disabled" if opt_in is not True else "no_trusted_resolver"
            return r
        phase = "authority"
        ticket_id = digest(t)
        with owner.hold(ticket_id) as g:
            if g is None or (type(g) is dict and any(g.get(k) is None for k in ("original","current"))):
                r["reason"] = "no_paired_bounds"
                return r
            claim = digest(g)
            # Both leases originate in the resolver. Verify their independent
            # identity for the entire live KV/ceiling input before representing
            # that common input once across the narrow C ABI.
            contract = digest(dict(ticket=ticket_id,call=g["call"]))
            require(all(g[a]["contract"]==contract for a in ("original","current")), "ledger scope")
            snapshot = {"call":dict(g["call"])}
            for a in ("original","current"):
                snapshot[a] = dict(g[a])
                del snapshot[a]["contract"]
            r["reservation_sha256"] = claim
            phase = "admission"
            at = now()
            d = policy(snapshot,at)
            r.update(action=d["action"],decision=d,reason=d["cause"])
            if d["action"]!="Compare":
                r["status"] = {"Denied":"aborted","ExistingPolicy":"handoff","Defer":"deferred"}[d["action"]]
                return r
            # A valid profile for *another* known document must also fail.
            require(all(t[k]==g["call"][k] for k in ("n","width","out","page","ram","host","power",
                    "checkpoint","tokenizer","execution","plan","prompt","reused"))
                    and all(g[a]["config"]==t[a] for a in ("original","current")), "other slot")
            require(type(owner.fixture) is bool and driver.fixture is owner.fixture, "simulation mismatch")
            if not owner.fixture:
                require(type(driver) is data["driver"]["ACDriver"], "unverified adapter")
            r.update(status="aborted",reason=None,chosen=dict(arm=arm,**job["spec"]),
                     fixture=driver.fixture,observation_origin="archived" if driver.fixture else "new",
                     native_match=False)
            phase = "prepare"
            submitted = False
            key = {k:g[arm][k] for k in KEY}

            def spawn(launch):
                nonlocal submitted,phase
                phase = "commit"
                require(not submitted,"duplicate launch")
                submitted = True
                # Consume once under the same serialized host. On refusal, even
                # the original binary is forbidden for the remainder of this slot.
                require(digest(g)==claim and owner.consume(ticket_id,claim) is True and digest(g)==claim,
                        "revoked reservation")
                require(digest(t)==ticket_id and digest(job["spec"])==t[arm], "changed job")
                require(policy(snapshot,now())==d,"stale bounds")
                dispatch = now()
                require(at<=dispatch<min(g[a]["expires"] for a in ("original","current")),
                        "expired while checking")
                r.update(host_dispatch_ns=dispatch,spawn_attempts=1,pre_spawn_ns=dispatch-start)
                phase = "running"
                return launch()

            record = driver.run(job,spawn)
            returned = now()
            phase = "observation"
            require(submitted and r["spawn_attempts"]==1 and returned>r["host_dispatch_ns"],"no launch")
            r.update(host_return_ns=returned,observed=observation(record["row"]))
            seen = observe(data,job,record,d[arm],at,r["host_dispatch_ns"],key)
            require(digest(g)==claim and digest(t)==ticket_id and owner.held(ticket_id,claim) is True
                    and digest(g)==claim and policy(snapshot,at,seen)["matched"],"owner or native audit")
            relative = seen["first"]-seen["start"]
            if not driver.fixture:
                lower = r["pre_spawn_ns"] + relative
                require(lower<=returned-start, "impossible first-token interval")
                r["first_from_selection_bounds_ns"] = [lower,returned-start]
            r.update(status="verified",native_match=True,accepted_predictions=True,relative_reader_ns=relative,
                     observed_path=seen["build"],observed_config=seen["config"])
        return r
    except Exception as err:
        r.update(status="aborted",reason=phase,error_type=type(err).__name__,accepted_predictions=False)
        return r
    finally:
        if not r["accepted_predictions"] and r["observed"]:
            r["observed"].pop("token_ids",None)
        r["host_end_ns"] = now()
