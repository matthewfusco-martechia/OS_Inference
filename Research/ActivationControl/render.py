"""Reconstruct the synthetic host and verify frozen arithmetic from local sources.
No compiler, resource allocation or launcher.
"""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOST = '47285b49f172bf04aac17dd2cf666104e7b31ec97227643f23eb0ebee7695e81'
ALIAS = 'f87df2ac153fe49921e24200823a4906ac7af21bbeba120db8f718c66c886bd4'
PREAMBLE = 'ec70ca7b8330eaf43786cdbeba2b816440611341c2ea48cfdef55ae8e4d358b1'
FUNCTION = '9665f1ee9b992ce6c8a2a9d3e4d4a1cbd19e1ba18a132cd1d522bacc19920ea4'
METAL = 'f3bdebd22288502b1eaf44c1e510b1bbe173646b9fd8d663967fd820bb5f603c'
GENERATED = '5e6368a0c58aa115546589ba46a93b3bb28be2d630935f71bc50c1f0c65dba0b'
CUSTOM = '92548fba86690996a30725ef96bb8e0e299b69a4559e71c60340e7e11c1cac5e'
CONTROL = '9ffab6405176576a4ce4b0541b7eb69b8d0b8e4bf4dbfbf81159b6cfcc749075'
SWIFT = 'df6a0d6ea03922e6e4c0d502afd1227db7da6f1d55a2678d6e1e49dd9ccd04bf'

def need(x, why):
    if not x:
        raise ValueError(why)

def checked(data, expected):
    need(sha256(data).hexdigest()==expected, 'source digest')
    return data

def probe():
    path = ROOT/'Research/OrderControl/compare.py'
    checked(path.read_bytes(), CONTROL)
    owner = runpy.run_path(str(path))
    source = owner['source']()
    checked(source, owner['HOST'])
    need(source.count(b'static int capture()')==1, 'capture boundary')
    body = checked((HERE/'capture.mm.in').read_bytes(), '9447281d41607604f92792157b7b71d7d6288a953756f46d467168ad193b2c54')
    host = source.split(b'static int capture()')[0] + b'#include <cstddef>\n' + body
    checked(host, HOST)
    swift = checked((ROOT/'Review/scripts/first_read/M5UnifiedFFN.swift').read_bytes(), SWIFT)
    need(swift.count(b'source: """\n')==1, 'activation boundary')
    fragment = swift.split(b'source: """\n')[1].split(b'\n            """')[0]
    wrapper = checked((HERE/'frozen.metal.in').read_bytes(), '2016455359006af19806c9993a94637fa1419d91ef7ee35a06583b272da63425')
    alias = checked(wrapper.replace(b'@FROZEN@', fragment), ALIAS)
    start = alias.index(b'kernel void frozen')
    need(start==74 and fragment.count(b'metal::abs(x)')==1, 'operand type')
    return host, checked(alias[start:], FUNCTION)

def compose(generated, custom):
    """Use the caller's pinned mlx-swift Source/Cmlx inputs as inert bytes."""
    checked(custom, CUSTOM)
    checked(generated, GENERATED)
    need(custom.count(b'return metal::utils() + source_;')==1, 'custom kernel preamble')
    left, right = b'return R"preamble(', b')preamble";'
    need(generated.count(left)==generated.count(right)==1, 'utils delimiter')
    pre = checked(generated.split(left)[1].split(right)[0], PREAMBLE)
    need(len(pre)==55112 and b'__metal_exp(static_cast<ctype>(x), mfast)' in pre
         and b'METAL_FUNC otype abs(itype x)' in pre, 'overloads')
    host, function = probe()
    return host, checked(pre+function, METAL)
