"""Recreate and check the nine observed M5 Pro coordinate planes offline."""
from pathlib import Path
from hashlib import sha256
from struct import pack
import json
import runpy

HERE = Path(__file__).resolve().parent
WIRE = '25d6969ab5b3b55724fc5849008cfecc0695883db0c9ee43b31cd03eef3c5067'
PLANE_FIELDS = ('valid', 'fixed_slot_differences', 'duplicates', 'missing', 'outside')


def need(condition, label):
    if not condition:
        raise ValueError(label)


def load(name):
    return runpy.run_path(str(HERE / (name + '.py')))


def wire():
    """Encode the measured coordinate formula, including all inactive records."""
    geometry = load('layout')
    result = bytearray()
    for plane in range(9):
        width = 8 if plane % 3 == 0 else 16
        for lane in range(32):
            result.extend(pack('<4I', plane, lane, 2, width))
            for slot in range(64):
                if slot >= width:
                    rec = slot, 2, 0xffffffff, 0xffffffff
                elif 3 <= plane <= 5:
                    x = (slot & 1) + 2 * (lane & 1) + 4 * ((lane >> 3) & 1)
                    x += 8 * ((slot >> 1) & (1 if plane == 3 else 3))
                    y = ((lane >> 1) & 3) + 4 * (lane >> 4) + 8 * (slot // (width // 2))
                    rec = slot, 1, x, y
                else:
                    rec = slot, 1, *geometry['legacy'](plane, lane, slot)
                result.extend(pack('<4I', *rec))
    return bytes(result)


def review(blob):
    need(type(blob) is bytes and len(blob) == 299520 and sha256(blob).hexdigest() == WIRE,
         'layout digest')
    direct = load('layout')['inspect'](blob)
    inverse = load('decode')['decode'](blob)
    for row in inverse['planes'].values():
        need(row.pop('multiplicity') == {1: row['valid']}, 'replication')
    need(direct == inverse and direct['complete'], 'independent coordinate counts')
    predict = load('predict')
    maps = predict['wire_maps'](blob)
    prior = {}
    for strict, name in ((False, 'existing'), (True, 'strict')):
        need(predict['terms'](maps, strict) == predict['terms'](None, strict),
             'mismatched term pairs')
        stimulus, expected = predict['reconstruct'](strict)
        predicted = predict['predict'](stimulus, maps, strict)
        need(expected == predicted, 'forward prediction')
        prior[name] = dict(length=len(predicted), sha256=sha256(predicted).hexdigest())
    correction = load('inverse')['score'](blob)
    need((correction['prefix'], correction['final']) == (65536, 32768), 'inverse')
    return dict(layout_sha256=WIRE, planes={name: {k: row[k] for k in PLANE_FIELDS}
                for name, row in direct['planes'].items()}, digest_reconstruction=prior,
                inverse_offline=correction, corrected_gpu_arithmetic_verified=False, timing=False)


if __name__ == '__main__':
    summary = review(wire())
    need(json.loads(json.dumps(summary)) == json.loads((HERE / 'expected.json').read_text()),
         'summary discrepancy')
    print(json.dumps(summary, sort_keys=True, indent=2))
