"""Post-exit projection for offline review only. No collector, owner or storage."""
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy

events = Path(__file__).resolve().parent.parent/'NaturalEvents/check.py'
if events.resolve(strict=True) != events or sha256(events.read_bytes()).hexdigest() != 'e6916edef04bdbbfa9edeffbe165c9d0d1889161725f34d725747d2689b14ff5':
    raise ValueError('event reader drift')
E = runpy.run_path(str(events))
sha, need = E['sha'], E['need']
receiver = events.parent.parent/'NaturalReceiver/commit.py'
if receiver.resolve(strict=True) != receiver or sha256(receiver.read_bytes()).hexdigest() != '81b632d38bbdef3211a5f96a52cb6c7175e4b784b92cea2c12d1748b5cd96d53':
    raise ValueError('receiver drift')
C = runpy.run_path(str(receiver))


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def read(raw):
    item = json.loads(raw)
    need(type(item) is dict and raw == encode(item), 'record encoding')
    return item


def packet(*, position, request, previous, claimed, expected_marker, terminal,
           outer_pin, supervisor, notice, load_bytes, outer, marker, receipt, log, stdout):
    """All expected identities, notice prefix and raw snapshots come from independent custody.
    Caller must separately pass the original primary checks. No new receipt or precommit.
    """
    need(type(position) is int and 0 <= position < 21 and type(request) is str
         and re.fullmatch('[0-9]{1,22}', request), 'action')
    need(all(type(h) is str and re.fullmatch('[0-9a-f]{64}',h) and int(h,16)
             for h in (previous,terminal,outer_pin)), 'pins')
    need(all(type(b) is bytes and b for b in
             (claimed,expected_marker,supervisor,notice,outer,marker,receipt,log,stdout)), 'snapshot')
    action = f'natural-{position:02}'
    need(claimed == encode(dict(action=action,previous=previous)), 'claim')
    need(marker == expected_marker and sha(receipt) == terminal, 'primary identity')
    item = read(receipt)
    need(set(item)=={'attempt','trace','result'} and encode(item['attempt'])==marker
         and item['attempt']['phase']=='natural' and type(item['attempt']['index']) is int
         and item['attempt']['index']==position, 'receipt')
    # The wrapper hashes the combined supervisor stream, never the model response here.
    need(re.fullmatch(rb'accuracy[0-9]{2}', notice) and
         [line for line in supervisor.splitlines() if line.startswith(notice+b' ')]
         == [notice+b' '+terminal.encode()], 'supervisor terminal')
    expected = dict(action=action,file=action+'.supervisor-'+request,observations=action+'.log',
                    previous=previous,exit=0,stdout=sha(supervisor),log=sha(log),terminal=terminal)
    need(outer==encode(expected) and sha(outer)==outer_pin, 'outer')
    rows = [read(line) for line in log.splitlines(keepends=True)]
    E['check'](rows,item['trace'],stdout,terminal,load_bytes=load_bytes,control_key='control52')
    return outer,marker,receipt,log,stdout


def audit(snapshot, *, count, retained, prior, marker_for, trusted, build):
    """Replay every retained predecessor. This function cannot authorize a position.

    marker_for is the independent frozen plan's marker maker. Supply historical
    primary and supervisor snapshots separately from the candidate delivery.
    """
    need(type(count) is int and 1 <= count <= 21 and type(retained) is tuple and
         len(retained) == count == len(snapshot['packets']), 'prefix length')
    need(type(prior) is dict and set(prior) == {'primary','outer','receiver'} and
         all(type(h) is str and re.fullmatch('[0-9a-f]{64}',h) and int(h,16)
             for h in prior.values()) and prior['receiver'] == snapshot['build'], 'roots')
    for i, row in enumerate(snapshot['packets']):
        need(type(row) is tuple and len(row)==5 and type(retained[i]) is dict, 'position')
        outer, marker, receipt, log, stdout = row
        # The Swift frame writer requires an LF. Never normalize a captured stream.
        need(type(stdout) is bytes and stdout.endswith(b'\n') and len(stdout)<=8<<20,
             'producer framing')
        packet(**retained[i], position=i, previous=prior['outer'],
               expected_marker=marker_for(i, prior['primary']),
               outer=outer, marker=marker, receipt=receipt, log=log, stdout=stdout)
        prior = dict(primary=sha(receipt), outer=sha(outer),
                     receiver=sha(snapshot['files'][f'{i:02}.delivery']))
    # Receiver verifies all challenges and precommit predecessors independently.
    records = C['history'](snapshot, build, trusted)
    need(len(records)==2*count and sha(records[-1])==prior['receiver'], 'receiver length')
    return dict(checked=count, heads=prior, launch_allowed=False, credit=False)
