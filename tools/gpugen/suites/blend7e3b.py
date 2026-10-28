"""The 2_10_10_10_FLOAT (7e3) blender's destination term under a constant or
alpha factor, which blend7e3 left unexplained. Each test: a first draw stores
'dest' unblended, then 64 draws, one per state s, each over 32 pixels (32 s
to 32 s + 31) with RB_BLENDCONTROL0 colour from the test (alpha ONE ADD
ZERO) and RB_BLEND_RED..ALPHA = constants(s), store the test's source.

Pixel p = 32 s + k: destination channel c is the 7e3 code (k' // 4) << 7 |
MANTISSAS[k' % 4], k' = (k + 11 c) % 32 (every exponent, four mantissas),
destination alpha ALPHAS[(k // 8) % 4]. Constant channel c of state s is
q / 1023, q = round((3 s + c) 1023 / 191); its alpha ALPHA_KS[s % 8].

Tests:
- 'zero source constant': ZERO ADD CONSTANT_COLOR, source 0.
- 'zero source inverse constant': ZERO ADD INV_CONSTANT_COLOR, source 0.
- 'source constant': ONE ADD CONSTANT_COLOR, source codes SOURCES[(k + 5
  c + s) % 8], alpha 1.
- 'zero source constant alpha': ZERO ADD CONSTANT_ALPHA, source 0.
- 'zero source source alpha': ZERO ADD SRC_ALPHA, source 0 with alpha
  ALPHAS[(k + s) % 4].
- 'zero source dest alpha': ZERO ADD DST_ALPHA, source 0.
- 'source constant subtract': ONE REV_SUBTRACT CONSTANT_COLOR, sources as
  'source constant'.
Read back raw (copy command 0).
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpugen  # noqa: E402
import rb  # noqa: E402
import rbdraw  # noqa: E402

STATES, PIXELS = 64, 32
ZERO, ONE, SRC_ALPHA, DST_ALPHA = 0, 1, 6, 10
CONSTANT_COLOR, INV_CONSTANT_COLOR, CONSTANT_ALPHA = 12, 13, 14
ADD, REV_SUBTRACT = 0, 4
NO_BLEND = 0x00010001
MANTISSAS = [0, 37, 85, 127]
ALPHAS = [0.0, 1 / 3, 2 / 3, 1.0]
ALPHA_KS = [0.0, 1.0, 0.5, 0.25, 1 / 3, 2 / 3, 0.75, 0.125]
SOURCES = [0, 37, 1 << 7 | 50, 3 << 7 | 64, 5 << 7 | 17, 6 << 7 | 100,
           7 << 7 | 127, 7 << 7]
# (name, source factor, op, destination factor, source kind)
TESTS = [('zero source constant', ZERO, ADD, CONSTANT_COLOR, 'zero'),
         ('zero source inverse constant', ZERO, ADD, INV_CONSTANT_COLOR,
          'zero'),
         ('source constant', ONE, ADD, CONSTANT_COLOR, 'codes'),
         ('zero source constant alpha', ZERO, ADD, CONSTANT_ALPHA, 'zero'),
         ('zero source source alpha', ZERO, ADD, SRC_ALPHA, 'alpha'),
         ('zero source dest alpha', ZERO, ADD, DST_ALPHA, 'zero'),
         ('source constant subtract', ONE, REV_SUBTRACT, CONSTANT_COLOR,
          'codes')]
FORMAT = 3


def bits(v):
    return struct.unpack('>I', struct.pack('>f', v))[0]


def value_7e3(c):
    e, m = c >> 7, c & 127
    return m / 512 if e == 0 else (128 + m) / 128 * 2.0 ** (e - 3)


def dest_code(k, c):
    k = (k + 11 * c) % 32
    return (k // 4) << 7 | MANTISSAS[k % 4]


def constants(s):
    return [bits(round((3 * s + c) * 1023 / 191) / 1023) for c in range(3)] + [
        bits(ALPHA_KS[s % 8])]


def dest_texture():
    out = []
    for p in range(rb.WIDTH * rb.HEIGHT):
        k = p % PIXELS
        out += [bits(value_7e3(dest_code(k, c))) for c in range(3)]
        out.append(bits(ALPHAS[(k // 8) % 4]))
    return out


def source_texture(kind):
    out = []
    for p in range(rb.WIDTH * rb.HEIGHT):
        s, k = divmod(p, PIXELS)
        if kind == 'codes':
            out += [bits(value_7e3(SOURCES[(k + 5 * c + s) % 8]))
                    for c in range(3)] + [bits(1.0)]
        else:
            out += [0, 0, 0, bits(ALPHAS[(k + s) % 4] if kind == 'alpha'
                                  else 1.0)]
    return out


def build(suite):
    shapes = rbdraw.Shapes()
    suite.add_texture('dest', dest_texture())
    for kind in ('zero', 'codes', 'alpha'):
        suite.add_texture(f'{kind} source', source_texture(kind))
    for name, sf, op, df, kind in TESTS:
        draws = [([('RB_BLENDCONTROL0', [NO_BLEND])], rb.fetch('dest'),
                  rb.RECT_DRAW)]
        for s in range(STATES):
            control = sf | op << 5 | df << 8 | ONE << 16
            draws.append(([('RB_BLENDCONTROL0', [control]),
                           ('RB_BLEND_RED', constants(s))],
                          rb.fetch(f'{kind} source') if s == 0 else {},
                          shapes.pixels(PIXELS * s, PIXELS)))
        registers, _, draw = draws[-1]
        rb.test(suite, name, f'{kind} source', rb.registers(FORMAT),
                gpugen.resolve_registers(rb.WIDTH, rb.HEIGHT, 6, 4,
                                         command=0),
                draw=draw, passes=draws[:-1], after_passes=registers)
    suite.set_inputs(shapes.inputs, 2)
