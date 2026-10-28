"""The 2_10_10_10_FLOAT (7e3) blender's factors, per blend op: which
exponent a term with a zero factor contributes, whether results normalize,
and what MIN and MAX select. Everything stays in range: sources and
destinations are 7e3 codes at exponents 0 to 7, alphas 0, 1/3, 2/3 and 1
(stored exactly in the 2-bit alpha) and constants in [0, 1].

A test per op (ADD, SUBTRACT, REV_SUBTRACT, MIN, MAX): a first draw stores
'dest' unblended, then 64 draws, one per state s = 8 i + j, each over 32
pixels (32 s to 32 s + 31) with RB_BLENDCONTROL0 colour SRC[i] op DST[j]
(alpha ONE ADD ZERO) and RB_BLEND_RED..ALPHA = constants(s), store
'source'. Pixel p = 32 s + k takes source codes CODES[k % 8], CODES[(k +
3) % 8], CODES[(k + 5) % 8] and alpha ALPHAS[(k // 2) % 4], destination
codes CODES[(k // 8 + s) % 8], CODES[(k // 8 + s + 2) % 8], CODES[(k // 8
+ s + 5) % 8] and alpha ALPHAS[(k // 8 + k) % 4]. Read back raw (copy
command 0).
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
ZERO, ONE, SRC_ALPHA, INV_SRC_ALPHA = 0, 1, 6, 7
DST_ALPHA, INV_DST_ALPHA = 10, 11
CONSTANT_COLOR, INV_CONSTANT_COLOR = 12, 13
CONSTANT_ALPHA, SRC_ALPHA_SATURATE = 14, 16
SRC = [ZERO, ONE, SRC_ALPHA, INV_SRC_ALPHA, DST_ALPHA, INV_DST_ALPHA,
       CONSTANT_COLOR, SRC_ALPHA_SATURATE]
DST = [ZERO, ONE, SRC_ALPHA, INV_SRC_ALPHA, DST_ALPHA, INV_DST_ALPHA,
       CONSTANT_COLOR, CONSTANT_ALPHA]
OPS = [('add', 0), ('subtract', 1), ('reverse subtract', 4), ('min', 2),
       ('max', 3)]
NO_BLEND = 0x00010001
CODES = [0, 37, 1 << 7 | 50, 3 << 7 | 64, 5 << 7 | 17, 6 << 7 | 100,
         7 << 7 | 127, 7 << 7]
ALPHAS = [0.0, 1 / 3, 2 / 3, 1.0]
KS = [0.0, 1.0, 0.5, 0.25, 0.3, 0.6, 0.75, 0.9]
FORMAT = 3


def bits(v):
    return struct.unpack('>I', struct.pack('>f', v))[0]


def value_7e3(c):
    e, m = c >> 7, c & 127
    return m / 512 if e == 0 else (128 + m) / 128 * 2.0 ** (e - 3)


def constants(s):
    return [bits(KS[s % 8]), bits(KS[(s + 3) % 8]), bits(KS[(s + 5) % 8]),
            bits(KS[(s // 8 + s) % 8])]


def textures():
    source, dest = [], []
    for p in range(rb.WIDTH * rb.HEIGHT):
        s, k = divmod(p, PIXELS)
        source += [bits(value_7e3(CODES[(k + o) % 8])) for o in (0, 3, 5)]
        source.append(bits(ALPHAS[(k // 2) % 4]))
        dest += [bits(value_7e3(CODES[(k // 8 + s + o) % 8]))
                 for o in (0, 2, 5)]
        dest.append(bits(ALPHAS[(k // 8 + k) % 4]))
    return source, dest


def build(suite):
    shapes = rbdraw.Shapes()
    source, dest = textures()
    suite.add_texture('source', source)
    suite.add_texture('dest', dest)
    for name, op in OPS:
        draws = [([('RB_BLENDCONTROL0', [NO_BLEND])], rb.fetch('dest'),
                  rb.RECT_DRAW)]
        for s in range(STATES):
            control = SRC[s // 8] | op << 5 | DST[s % 8] << 8 | ONE << 16
            draws.append(([('RB_BLENDCONTROL0', [control]),
                           ('RB_BLEND_RED', constants(s))],
                          rb.fetch('source') if s == 0 else {},
                          shapes.pixels(PIXELS * s, PIXELS)))
        registers, _, draw = draws[-1]
        rb.test(suite, name, 'source', rb.registers(FORMAT),
                gpugen.resolve_registers(rb.WIDTH, rb.HEIGHT, 6, 4,
                                         command=0),
                draw=draw, passes=draws[:-1], after_passes=registers)
    suite.set_inputs(shapes.inputs, 2)
