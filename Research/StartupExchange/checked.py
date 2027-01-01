"""Offline text only. No build or receipt writer."""
import hashlib, json, re
from pathlib import Path
HERE=Path(__file__).resolve().parent
DEV=HERE.parents[1]
EVID=DEV/'Review/docs/prefill'
CAP=192<<20

def require(ok):
    if not ok:
        raise ValueError('inconsistent evidence')

def read(path,pin):
    raw=path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==pin)
    return raw

def verify_dependencies(mlx_swift_source):
    SRC=Path(mlx_swift_source).resolve(strict=True)
    read(DEV/'Apps/BaselineBench/Package.resolved','817ce4b7c85deb7ba149aebac1d50ca2184ac5985d2ce96b5b7ecedf54013e29')
    for path,pin in {
        'MLX/Memory.swift':'eaf6c9ed3dbda0d38169be3f61302018d5add29b6cfdcbf329f541a739dc8e7a',
        'Cmlx/mlx/mlx/backend/metal/allocator.cpp':'b317edbeda67afbafe63a4abe685c810b1fb0fd7d94f5f5ee17a7773bf97c65f',
        'Cmlx/mlx/mlx/backend/metal/allocator.h':'5ca3b085cc210f23c719175960921b51c39aed823a10736f95edd5b9bfbb0fff',
        'Cmlx/mlx/mlx/backend/common/buffer_cache.h':'a4b4ea74476ad681a9a5db2063ae3939108a60b0df2014b590338bd1cccf0205',
        'Cmlx/mlx-c/mlx/c/memory.cpp':'ae57e430afe8cbbec45a90dd3a47b9ab246fff75f906a12e861a07392902f1de',
        'Cmlx/include/mlx/c/memory.h':'aa9241e80f661bcfdf4e1a9eb6123be52d3476fdbc6f7288dd3a3c5290b53be9'
    }.items():
        file=SRC/path
        require(file.resolve()==file)
        read(file,pin)

PINS={
    'Research/ProjectSession/Probe.swift': '3c8553f2e4da8b37aaded00fdfd649cd6c3e89bc05f044496f1b381559a953cc',
    'Review/Research/ProjectRestoreCap/Phases.swift.in': '6101c3ac3aa91a86a8a2934f7834e68cbe2cd36e473c2b54081040cb367022ac',
    'scripts/project/build.sh': '5e03efdc8dd99e94a7af7e8e7b1ef1e83fa1418257645aca8e98b2b68a62f086',
    'Research/ProjectFallbackAudit/check.py': 'ac5b46b2f9e433ac8dbc828af4bba940f698b33aed5080cb81f8dc224b2b56a1',
}
PROBE, HELPER, BUILD, AUDIT = PINS
HEADER = '#error("Offline only. Requires independent registration and review.")\nimport Darwin\nimport Dispatch\n'
INSERT = {
    '        let planData = try Data(contentsOf: root.appendingPathComponent("manifest.json"))':
    '''        guard argv.count == 6, argv[2] == "8192", argv[5] == "baseline",
              env["OS_PROBE_TIMING_ONLY"] != "1",
              ((mode == "fresh" && run == "cutover-00") ||
               (mode == "restored" && run == "cutover-01"))
        else { throw ArchiveError.invalid }
''',
    '        let initClock = Clock()':
    '''        let pilot = try RestorePhases()
        defer { pilot.restore() }
        try pilot.start(loaded: true)
''',
    '        let initialization = initClock.seconds': '        try pilot.mark(2)\n',
    '                let reused = try reader.generate(prompt, limit: 64, independent: true, sink: sink)': '                try pilot.mark(3)\n',
    '                    let used = try runner.generate(prompt, scope: scope, agent: c.slot, shareable: c.project_tokens,': '                    try pilot.mark(3)\n',
    '            try record(result)\n            previous = c': '            try pilot.finish()\n',
}

NATIVE='''
    // This isolated host has no other cache-limit callers. MLX exposes only swap.
    private func exchange(_ target: Int) throws -> Int {
        var old: size_t = 0
        guard mlx_set_cache_limit(&old, target) == 0, old >= 0
        else { throw ArchiveError.invalid }
        return old
    }

    func start(loaded: Bool) throws {
        guard loaded else { throw ArchiveError.invalid }
        // First allocator action, before any reader, MLX work or await.
        initial = try exchange(0)
        changed = true
        expected = initial
        guard try exchange(initial) == 0 else { throw ArchiveError.invalid }
        try mark(0)
        expected = min(initial, 192 << 20)
        guard try exchange(expected) == initial else { throw ArchiveError.invalid }
        try mark(1)
    }

    func restore() {
        if changed { _ = try? exchange(initial) } // unwinding an already failed run only
    }

    func finish() throws {
        try mark(12)
        guard try exchange(initial) == expected else { throw ArchiveError.invalid }
        expected = initial
        try mark(13)
        changed = false
    }

    func mark(_ phase: Int) throws {
        try verifyDescriptor()
        let tick = DispatchTime.now().uptimeNanoseconds
        let observed = try exchange(expected)
        var usage = rusage()
        guard tick > last, observed == expected,
              getrusage(RUSAGE_SELF, &usage) == 0, usage.ru_maxrss > 0
        else { throw ArchiveError.invalid }
        let line = "\\(phase) \\(tick) \\(expected) \\(observed) \\(usage.ru_maxrss)\\n"
'''

def render():
    read(DEV/'Apps/BaselineBench/Package.resolved','817ce4b7c85deb7ba149aebac1d50ca2184ac5985d2ce96b5b7ecedf54013e29')
    files={name:read(DEV/name,pin).decode() for name,pin in PINS.items()}
    text=files[PROBE]
    for anchor, addition in INSERT.items():
        require(text.count(anchor)==1)
        text=text.replace(anchor,addition+anchor)
    old=HEADER+text+'\n'+files[HELPER]
    require(hashlib.sha256(old.encode()).hexdigest()=='ee6e23d9b39a7bdc0db2f7235243477cfa13f3a888fef70945a197e02a47dd89')
    start=old.index('    func start(loaded: Bool)')
    end=old.index('        let data = Data(line.utf8)',start)
    host=old[:start]+NATIVE+old[end:]
    host=host.replace('    private(set) var failed = false\n','')
    return host.replace('import Darwin\n','''#if !os(macOS) || !arch(arm64) || !OS_PROJECT_PROBE || OS_PROJECT_PARALLEL_HASH || OS_PROJECT_STOP || OS_PROJECT_COMBINED
#error("Serial macOS arm64 research only")
#endif
import Cmlx
import Darwin
''').replace('OS_RESTORE_PHASE_FD','OS_STARTUP17_PHASE_FD')

def phases(raw,start_ns,end_ns):
    require(type(raw) is bytes and len(raw)<=768 and raw.count(b'\n')==6 and raw.endswith(b'\n'))
    require(all(type(x) is int for x in (start_ns,end_ns)) and 0<start_ns<end_ns<2**63)
    last=start_ns
    high=0
    for p,line in zip((0,1,2,3,12,13),raw[:-1].split(b'\n')):
        require(re.fullmatch(rb'(?:0|[1-9][0-9]{0,18})(?: (?:0|[1-9][0-9]{0,18})){4}',line))
        phase,tick,want,actual,rss=map(int,line.split())
        if p==0:
            initial=actual
        require(p==phase and last<tick<end_ns and high<=rss<12<<30 and rss>0)
        require(want==actual<2**63 and want==(initial if p in (0,13) else min(initial,CAP)))
        high,last=rss,tick
    return dict(original=initial,changed=initial>CAP,rss=high)

def history():
    output={}
    for length,pin in [(8192,'e578c8de1d0b82539eb1c68439ef13c31c8a7d8baaa1551ea3f81a3a101bd33c'),
                       (32704,'35be0132fc24f603a25101901b34755811039f45b706bbd65bbde21ab98074da')]:
        root=EVID/f'project-cycle2/evidence/rc-{length}-01'
        index=json.loads(read(root/'index.json',pin))
        marks=[]
        for i in range(10):
            name=f'{i:02}.json'
            m=json.loads(read(root/'data'/name,index['files'][name]))['phases']['marks']
            require(m[0]['point']==0 and m[-1]['point']==13 and m[0]['active']==8307927048)
            require(all(x['limit']==(CAP if i>=6 and 0<x['point']<13 else 48962627174) for x in m))
            marks.extend(m)
        output[length]=dict(initial=marks[0]['limit'],highest_capped_cache=max(x['cache'] for x in marks if x['limit']==CAP))
    return output

def long_anchor():
    root=EVID/'project-cycle/evidence/v9-32704'
    report=json.loads(read(root/'project.json','c8104c34d06fadb6b5c11c9dd15590825dc15c5f07118fc1ab819af22815bca9'))
    def row(phase,i):
        name=f'32704-{phase}/results.jsonl'
        return json.loads(read(root/name,report['files'][name]).splitlines()[i])
    a,b=row('controls',0),row('agents',4)
    require((a['route'],b['route'])==('fresh','shared'))
    require(all(r['case']=='baseline' and r['audit'] and not r['cancelled'] and r['processed']==32704
                and r['reused']==0 and r['cache_bytes']==32767*46080 for r in (a,b)))
    require(a['ids']==b['ids'] and len(a['ids'])==64 and a['cache_sha256']==b['cache_sha256'])
    require(report['lengths']['32704']['fresh_quality']['baseline']['exact'] is True)
    require([i for i,t in enumerate(a['ids'],1) if t in (151643,151645)]==[28,30])
    require((a['allocated_bytes'],b['allocated_bytes'])==(1557135360,1533542400))
    return dict(active=a['cache_sha256'],ids=hashlib.sha256(json.dumps(a['ids'],separators=(',',':')).encode()).hexdigest())

if __name__=='__main__':
    print(json.dumps(dict(enabled=False,host=hashlib.sha256(render().encode()).hexdigest(),history=history(),long=long_anchor()),indent=2))
