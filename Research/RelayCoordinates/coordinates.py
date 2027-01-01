"""Offline symbolic ownership join. No Metal, model, session or numerical oracle."""
from hashlib import sha256
from pathlib import Path
from struct import unpack_from
import json
import runpy
import sys

PINS = {
    'AttentionOwnership/layout.py': 'ff62d302c0906ca42702564f02bb300ad6a7bd1812ffe93bf0af29f238d8df48',
    'AttentionOwnership/replay.py': 'db87683f4dd2c793a5807c543b9c66c0726d09036a069d8384629a060eee0f89',
    'AttentionRelay/work.py': '5557093376d117d27d6dcd2cf20a2878f206138f2a5b54e29c763e6b6fcb4e6c',
    'AttentionRelay/relay.py': 'a0b7103ac7c35996c2a21de9890a4cb8801eb5068702894b2cede0a0532f6079',
    '../Review/scripts/first_read/M5AttentionNext.swift':
        '448110f13d96adc574afba2fd96dda55f20c9c44b70b91c17af007d4b78f29dd',
}
WIRE = '25d6969ab5b3b55724fc5849008cfecc0695883db0c9ee43b31cd03eef3c5067'


def require(ok, why):
    if not ok:
        raise ValueError(why)


def decode(raw):
    require(len(raw) == 299520 and sha256(raw).hexdigest() == WIRE, 'coordinate identity')
    planes = []
    for plane in range(9):
        length = 8 if plane % 3 == 0 else 16
        coords = {}
        for lane in range(32):
            offset = (plane * 32 + lane) * 65 * 16
            require(unpack_from('<4I', raw, offset) == (plane, lane, 2, length), 'extent')
            for i in range(length):
                slot, valid, x, y = unpack_from('<4I', raw, offset + 16*(1+i))
                require((slot, valid) == (i, 1), 'inactive')
                coords[lane, i] = x, y
        width = 16 if length == 8 or plane == 7 else 32
        require(set(coords.values()) == {(i % width, i // width)
                                         for i in range(32*length)}, 'coordinate coverage')
        planes.append(coords)
    return planes


def load(root):
    root = Path(root).resolve()
    for name, pin in PINS.items():
        require(sha256((root / name).read_bytes()).hexdigest() == pin, name)
    w = runpy.run_path(str(root / 'AttentionRelay/work.py'))
    emitter = w['M']
    bridge = (root / '../Review/scripts/first_read/M5AttentionNext.swift').read_text()
    host = emitter['host'](bridge)
    require('grid: (((m + 63) / 64) * 64, 160, 1), threadGroup: (32, 4, 1)' in host
            and 'threadgroup uint relay[2304]' in host
            and 'outputShapes: [[1, m, 40, 128]]' in host, 'grid')
    for send in (True, False):
        code = emitter['transport'](send)
        require('1152u*(uint(kb)&1u)' in code and '32u*(relayGroup&1u) + relayLane' in code,
                'address')
        for name, first, n in [('Stile.elems()', 0, 16), ('factor', 16, 2)]:
            addr = f'packet[64u*({first}u+j)]'
            expr = (f'{addr} = as_type<uint>({name}[j]);' if send else
                    f'{name}[j] = as_type<float>({addr});')
            require(f'j<{n}u; ++j) {{ {expr} }}' in code, 'packet')
    replay = runpy.run_path(str(root / 'AttentionOwnership/replay.py'))
    return w, decode(replay['wire']())


def geometry(w):
    shapes = tuple((s, min(2044, 32703-s)) for s in range(2044, 32703, 2044))
    require(shapes == w['shapes'](32704), 'operator shapes')
    visible = rows = traced = 0
    for call, (start, m) in enumerate(shapes, 1):
        end = start+m
        require(w['enabled'](32704, start, m, 33792, True), 'pitch')
        trace = w['trace_fields'](start, m)
        require(trace['head'] == (call*7) % 40 and trace['tile_bf16'] == (m-1984)*128,
                'trace geometry')
        traced += m-1984
        for gx in range(64):
            for sg in range(2):
                block, group, send = w['index'](gx, sg)
                require(send and w['index'](gx, sg+2) == (block, group, False)
                        and 64*block+16*group == 32*gx+16*sg, 'row ownership')
                full, stop = w['limits'](start, m, block)
                base = start + 64*block
                require(full == base//32 and stop == (min(base+64, end)+31)//32, 'mask limits')
                for r in range(16):
                    q = base + 16*group + r
                    if q >= end:
                        continue  # No output. No claim about padded-row arithmetic.
                    rows += 1
                    # Entire fast prefix is visible. Check clipped edge intervals separately.
                    count = full*32
                    for slab in range(full, stop):
                        lo = slab*32
                        count += max(0, min(end, lo+32, q+1)-lo)
                    require(count == q+1, 'causal coverage')
                    visible += count
    require(rows == 30659 and traced == 899 and
            visible == (32703*32704-2044*2045)//2, 'triangle')
    return dict(rows_per_head=rows, query_head_rows=40*rows, sampled_rows=traced,
                visible_pairs_per_layer=40*visible)


def label(q, k, head, start, end):
    return (head, head//5, q, k, 'history' if k < start else 'live' if k < end else 'pad',
            q < end and k <= q)


def exchange(w, planes, call, gx, head, first, stop, fault=None):
    """Replay a contiguous subrange with local prime and drain. No cross-window state."""
    start, m = w['shapes'](32704)[call-1]
    end = start+m
    full, limit = w['limits'](start, m, gx//2)
    require(0 <= first < stop <= limit and 0 <= head < 40, 'range')
    a, b, c = planes[3:6] if fault == 'strict' else planes[:3]
    shared = [None]*2304
    checks = 0
    for tick in range(first, stop+1):
        if tick < stop:
            written = set()
            for sg in range(2):
                block, group, _ = w['index'](gx, sg)
                base = start+block*64+group*16
                for lane in range(32):
                    for j in range(18):
                        at = w['slot'](tick % 2, sg, lane, j)
                        require(at not in written, 'writer collision')
                        written.add(at)
                        if j < 16:
                            x, y = planes[8][lane, j ^ (8 if fault == 'half' else 0)]
                            value = label(base+y, tick*32+x, head, start, end)
                        else:
                            row = (j-16) ^ int(fault == 'factor')
                            value = (head, base+planes[8][lane, row*4][1], tick, lane)
                        shared[at] = value
            require(written == set(range(tick%2*1152, tick%2*1152+1152)), 'bank')
        if tick == first:
            continue
        slab = tick-1
        bank = (slab - int(fault == 'stale')) % 2
        for sg in range(2):
            base = start+gx*32+sg*16
            for lane in range(32):
                packet = [shared[w['slot'](bank, sg+2, lane, j)] for j in range(18)]
                for j in range(16):
                    x, y = a[lane, j%8]
                    k = slab*32 + 16*(j//8) + x
                    q = base+y
                    origin = 'pad' if k >= end else 'live' if k >= start else 'history'
                    active = q < end and (slab < full or (k < end and k <= q))
                    require(packet[j] == (head, head//5, q, k, origin, active), 'probability')
                    require(packet[16+(j//4)%2] == (head, q, slab, lane), 'factor')
                    col, row = c[lane, j]
                    require(packet[16+(j//4)%2] == (head, base+row, slab, lane), 'factor')
                    # PV B's second dimension identifies a key within each K16,
                    # not an output row. Check its fixed load independently.
                    sn = 8*((lane>>3)&1)+4*(lane&1)
                    sm = 4*(lane>>4)+((lane>>1)&3)
                    require(b[lane, j] == (sn+j%4+16*(j//8), sm+8*((j//4)%2)),
                            'value key/column')
                    checks += 1
    return checks


def audit(root):
    w, planes = load(root)
    result = geometry(w)
    # The same contiguous 32 columns repeat at offsets 0,32,64,96.
    require({(x+d, y) for x, y in planes[2].values() for d in range(0,128,32)}
            == {(x,y) for x in range(128) for y in range(16)}, 'output strips')
    checks = 0
    for call in (1, 8, 15):
        start, m = w['shapes'](32704)[call-1]
        for gx in (0, 1, 62, 63):
            full, stop = w['limits'](start, m, gx//2)
            for head in (0, 4, 5, 39):
                for lo, hi in ((0, 4), (start//32-1, start//32+2), (full-1, stop)):
                    checks += exchange(w, planes, call, gx, head, lo, hi)
    return dict(result, representative_probability_checks=checks, timing=False,
                hardware_verified=False, authorized=False, layout_sha256=WIRE)


if __name__ == '__main__':
    print(json.dumps(audit(sys.argv[1]), sort_keys=True))
