"""Replay the two published warm tails with the registered plans. No tokenizer or live inputs."""
from hashlib import sha256
from pathlib import Path
import json
import runpy

ROOT = Path(__file__).resolve().parents[2]/'Review'
R = ROOT/'Research'
E = ROOT/'docs/prefill/project-cycle2/evidence'
PINS = {
    'screen': ('1a936ada18b679979e4ec05124d48eb53de98002878981c23eb67801c1c8a3ba',
               '8901db4f5e1448c775d6dc962e2a3c2371134186dbc74909f46aa6cc05d26f4f',
               '681290a37af501cf0627142fbaf3c021f048c5af0ad0b0c1cf992efbed27a3d9'),
    'prompt': ('c9a62e9faa169d4529716760d6724dba356065dbc58c422153c3f9fd5e6cde27',
               '561af2927466b14ea203e92043bb07a44f8f3841f4a44fb29c777df453a765d2',
               'd3486dab06cc99f1228f7447e3db73190249a3017269d62b85d525d3f80ad03c'),
    'generation': ('2d9c43abacdcda8411fd42a81cfdba7383fe037d3c0dde9138af617d22fab89c',
                   'f724fd1f198b8582ca203bad707732a173e538b17463d01e09622645d08aa0e2',
                   '4164cbb501d5a2770c0e42b3d2ceb68aefab62df51dec97ce334ca1f7ff9baf8'),
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path, pin):
    check(path.resolve() == path and path.is_file(), 'unavailable or indirect evidence')
    data = path.read_bytes()
    check(sha256(data).hexdigest() == pin, 'unreviewed bytes')
    return data


def helper(path, pin):
    read(path, pin)
    return runpy.run_path(str(path))


def package(stage):
    index_pin, pin, stamp = PINS[stage]
    root = E/f'w-{stage}-32704-01'
    index = json.loads(read(root/'index.json', index_pin))
    check(index['study'] == dict(kind='warm',stopped=False,pin=pin,evidence=stamp), 'changed panel')
    data = root/'data'
    registry = json.loads(read(data/'registry.json',stamp))
    check(index['files'] == {**registry['files'], 'plan.json':pin, 'registry.json':stamp,
                             'verified.json':registry['report_sha256']}, 'broken archive link')
    read(root/'summary.json', index['summary_sha256'])
    return data, json.loads(read(root/'verified.json', index['report_sha256']))


def replay(stage):
    check(stage in ('prompt','generation'), 'expected one of two registered tails')
    screen,screen_doc = package('screen')
    tail,doc = package(stage)
    Q = helper(R/'ProjectWarmQueueAudit/audit.py','b13e8945e1215d7f3ad3f0dedc3cc1b9a9707d95641026c7aba598d23476e110')
    review = Q['source']('ProjectWarmReview/review.py',
                         '027dd360c4be8e954ecebfa3a5d90ffc4c581b34d945524eab870a10314c79a4')
    visible = Q['source']('ProjectVisibleCallback/review.py',
                          '463d47882bc0fb764679a3dc709d97fced781812e687e13eb0ed075fb0e36901')
    lib, warm = review['L'], review['E']['Warm']
    tools = lib['P']
    tools['sources'](ROOT,tools['DEPS'],tools['LIB'])
    reg = helper(ROOT/'scripts/project/registration.py',
                 'e09097d6a27af97a0d775d0d2e27ab06fe36458e798ee0970708f0b0455516e5')
    # Same registered-control substitution as ProjectWarmQueueAudit, now
    # including the prompt arm. Never regenerate fixtures or decode answers.
    class Public(lib['Study']):
        def load(self, root, pin):
            check(root in (screen, tail), 'unregistered directory')
            profile = 'screen' if root==screen else stage
            check(pin == PINS[profile][1], 'unregistered plan')
            raw = lib['read'](root,'plan.json',pin)
            p = self.parse(raw)
            reg_id = reg['registration'](p['binary'])
            check(raw == lib['encode'](p) and p['profile']==profile and p['n']==32704
                  and p['revision']==warm.revision and p['sources']==warm.source
                  and p['additional']==warm.files()
                  and (p['commands'],p['arms'])==warm.schedule(32704,profile)
                  and p['inputs']==reg_id['inputs_sha256'] and p['checkpoint']==reg_id['checkpoint_sha256'],
                  'different scheduling, profile or input identity')
            return p

    study = Public((reg,),warm)
    panel = review['_review'](study,screen,tail,stage=stage,include_pairs=True,
                              screen_pin=PINS['screen'][1],screen_stamp=PINS['screen'][2],
                              tail_pin=PINS[stage][1],tail_stamp=PINS[stage][2])
    plan = study.load(tail,PINS[stage][1])
    registry = study.parse(lib['read'](tail,'registry.json',PINS[stage][2]))
    result = study.parse(lib['read'](tail,'verified.json',registry['report_sha256']))
    review['same'](doc,dict(result,screen_link=panel['eligibility'],
                           latency_review={k:v for k,v in panel.items() if k!='pairs'}),'tail export')
    review['same'](screen_doc,study.parse(lib['read'](screen,'verified.json',
        study.parse(lib['read'](screen,'registry.json',PINS['screen'][2]))['report_sha256'])),'screen export')
    records = [study.parse(lib['read'](tail,name,registry['files'][name]))
               for name in (f'{i:02d}.json' for i in range(200))]
    vis = visible['review'](plan,result,records)
    check(vis['latency_usable'] is True and vis['checked_jobs']==400, 'first digit mismatch')
    return panel,result,records,vis,Q
