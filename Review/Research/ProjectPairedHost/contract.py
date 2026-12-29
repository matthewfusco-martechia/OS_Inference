"""Synthetic receipt shape for the private one-step collector. No device or input reads."""
PROFILE = "qwen3-14B-4bit-yarn4-mlx-f718469-2048-balanced-currentBF16-affine4-g64-v1"
CHECKPOINT = "19b25c8206000ca3a83f12addd1c0f015557519da055ac09d278d8cbf5029754"
MANIFEST = "87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7"
PROMPTS = ["616d68883c41c9c02a3a6a9b219d30356ef0fd8638a071d8613277ac9539e1d9",
           "9f8555d701b186d4a60beb63b738d359438fd9f49b9319bf8b208df098452a43"]
COMMON = [17,16,20,22,23,18,220,19,23,22,17,16,21,220,24,21,18,20,22,17,220]
IDS = [COMMON+[23,18], COMMON+[17,22]]
MEMORY = dict(held_bytes=519045120, prepared_bytes=235929600, writer_bytes=235929600,
              reserve_bytes=117964800, required_bytes=1108869120, scratch_bytes=23101440,
              retiring_bytes=0, credited_bytes=0)


def commands():
    return [["paired",f"pair-8192-{i:02}","serial" if i < 2 else "pair",("ab","ba")[i%2],
             ("normal","normal","veto","cancel","revoke")[i//2]] for i in range(10)]


def mock(i):
    if type(i) is not int or not 0 <= i < 10:
        raise ValueError("unregistered index")
    _,run,arm,order,fault = commands()[i]
    status,staged,accepted,denied = {
        "normal": ("ok",3,3,0),
        "veto": ("veto",0,0,1),
        "cancel": ("cancelled",2,2,1),
        "revoke": ("revoked",3,1,2)
    }[fault]
    count = 2 if arm=="serial" else int(fault!="veto")
    branches = []
    for s in (0,1):
        eighth = "ab"[s]*64
        ninth = "cd"[s]*64
        delivery = bool(accepted & (1 << s))
        callbacks = list(range(200+30*s,222+30*s)) + ([400+s] if delivery else [])
        branches.append(dict(slot=s,case=("agent_a","agent_b")[s],prompt_sha256=PROMPTS[s],
            control_ids=IDS[s][:22],control_ns=list(range(100+30*s,122+30*s)),control_sha256=eighth,
            ids=IDS[s][:len(callbacks)],callback_ns=callbacks,prepared_sha256=eighth,
            active_tokens=8191+len(callbacks),active_sha256=ninth if delivery else eighth,
            held_sha256=eighth))
    return dict(schema=1,n=8192,run=run,arm=arm,order=order,fault=fault,status=status,
        profile=PROFILE,checkpoint_sha256=CHECKPOINT,manifest_sha256=MANIFEST,
        start_ns=1,ready_ns=20,begin_ns=299,commit_ns=[300,320][:count],drain_ns=[310,330][:count],
        end_ns=500,peak_mlx_bytes=1<<30,peak_footprint_bytes=2<<30,peak_resident_bytes=3<<30,
        counts=dict(submitted=count,drained=count,discarded=int(fault=="veto"),
            staged_mask=staged,accepted_mask=accepted,callbacks=44+int(bool(accepted&1))+int(bool(accepted&2)),
            revoked_mask=denied,wrapped=720,returned=720,unmapped=480,published=0,retries=0),
        memory=dict(MEMORY),branches=branches)
