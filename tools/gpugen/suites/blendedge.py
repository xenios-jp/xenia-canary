"""Blender corners the `targets` random states reach and the controlled
blend suites don't: 16-bit subtraction and MIN/MAX of fractional products,
7e3 under a SRC_ALPHA_SATURATE destination factor, format 12 MIN/MAX of
nearly equal terms, 16_16_16_16_FLOAT over NaN and infinite destinations,
and 32_FLOAT subtraction of products past 2^29.

Each test stores its format's 'dst' texture unblended, then blends its
'src' texture with the test's RB_BLENDCONTROL0 (colour and alpha alike) and
CONSTANT. Textures (64x32 float4, texel i = x + 64y), per format:
- 16_16_16_16: channels uniform in [-1.5, 1.5).
- 2_10_10_10_FLOAT: colour uniform in [0, 32), alpha in [0, 1].
- 2_10_10_10_FLOAT_AS_16_16_16_16: colour uniform in [0, 0.1) for x < 32,
  [0, 2) beyond, alpha in [0, 1].
- 16_16_16_16_FLOAT: channels uniform in [-2, 2), every fifth channel NaN,
  +inf, -inf, -NaN or 65504 in turn.
- 32_FLOAT: red a float of random sign and magnitude 2^[-100, 100).
Read back raw (copy command 0).
"""

import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpugen  # noqa: E402
import rb  # noqa: E402

ZERO, ONE, SRC_COLOR, INV_SRC_COLOR, SRC_ALPHA = 0, 1, 4, 5, 6
DST_COLOR, INV_DST_COLOR, DST_ALPHA, INV_DST_ALPHA = 8, 9, 10, 11
CONSTANT_COLOR, SRC_ALPHA_SATURATE = 12, 16
ADD, SUBTRACT, MIN, MAX, REV_SUBTRACT = 0, 1, 2, 3, 4
NO_BLEND = 0x00010001
CONSTANT = (0.3171, -0.2208, 0.8513, 0.0917)
SPECIALS = [math.nan, math.inf, -math.inf, -math.nan, 65504.0]
f2w = gpugen.f2w
OPS = [('add', ADD), ('subtract', SUBTRACT), ('reverse subtract',
                                              REV_SUBTRACT),
       ('min', MIN), ('max', MAX)]


def names(fs, op, fd):
    return f'{fs} {op} {fd}'


# (format name, ColorRenderTargetFormat, resolve format, bytes, tests of
# (name, source factor, op, destination factor))
CASES = [
    ('16_16_16_16', 5, 26, 8,
     [(names(a, o, b), fa, op, fb)
      for a, fa, b, fb in (('SRC_ALPHA', SRC_ALPHA, 'INV_SRC_COLOR',
                            INV_SRC_COLOR),
                           ('CONSTANT_COLOR', CONSTANT_COLOR, 'DST_COLOR',
                            DST_COLOR))
      for o, op in OPS if op != ADD]),
    ('2_10_10_10_FLOAT', 3, 6, 4,
     [(names(a, o, 'SRC_ALPHA_SATURATE'), fa, op, SRC_ALPHA_SATURATE)
      for a, fa in (('ONE', ONE), ('CONSTANT_COLOR', CONSTANT_COLOR),
                    ('SRC_COLOR', SRC_COLOR))
      for o, op in OPS if op != MIN]),
    ('2_10_10_10_FLOAT_AS_16_16_16_16', 12, 6, 4,
     [(names(a, o, b), fa, op, fb)
      for a, fa, b, fb in (('DST_ALPHA', DST_ALPHA, 'INV_DST_COLOR',
                            INV_DST_COLOR),
                           ('INV_DST_ALPHA', INV_DST_ALPHA, 'INV_DST_COLOR',
                            INV_DST_COLOR),
                           ('ONE', ONE, 'DST_COLOR', DST_COLOR))
      for o, op in OPS if op in (MIN, MAX)]),
    ('16_16_16_16_FLOAT', 7, 26, 8,
     [('ONE max SRC_COLOR', ONE, MAX, SRC_COLOR),
      ('CONSTANT_COLOR max SRC_COLOR', CONSTANT_COLOR, MAX, SRC_COLOR),
      ('ONE min ONE', ONE, MIN, ONE), ('ONE add ONE', ONE, ADD, ONE)]),
    ('32_FLOAT', 14, 6, 4,
     [(names('SRC_COLOR', o, 'INV_SRC_COLOR'), SRC_COLOR, op, INV_SRC_COLOR)
      for o, op in OPS if op in (ADD, SUBTRACT, REV_SUBTRACT)]),
]


def texture(rng, fname):
    out = []
    for i in range(rb.WIDTH * rb.HEIGHT):
        x = i % rb.WIDTH
        if fname == '16_16_16_16':
            v = [rng.uniform(-1.5, 1.5) for _ in range(4)]
        elif fname == '2_10_10_10_FLOAT':
            v = [rng.uniform(0, 32) for _ in range(3)] + [rng.random()]
        elif fname == '2_10_10_10_FLOAT_AS_16_16_16_16':
            top = 0.1 if x < 32 else 2.0
            v = [rng.uniform(0, top) for _ in range(3)] + [rng.random()]
        elif fname == '16_16_16_16_FLOAT':
            v = [SPECIALS[(4 * i + c) // 5 % 5] if (4 * i + c) % 5 == 4
                 else rng.uniform(-2, 2) for c in range(4)]
        else:
            v = [rng.choice((-1, 1)) * 2.0 ** rng.uniform(-100, 100), 0, 0,
                 0]
        out += [f2w(c) for c in v]
    return out


def build(suite):
    rng = random.Random(0xED6E)
    suite.set_inputs(rb.RECT, 2)
    for fname, rt_format, dest_format, nbytes, tests in CASES:
        suite.add_texture(f'{fname} src', texture(rng, fname))
        suite.add_texture(f'{fname} dst', texture(rng, fname))
        state = rb.registers(rt_format) + [
            ('RB_BLEND_RED', [f2w(v) for v in CONSTANT])]
        resolve = gpugen.resolve_registers(rb.WIDTH, rb.HEIGHT, dest_format,
                                           nbytes, command=0)
        for name, fs, op, fd in tests:
            c = fs | op << 5 | fd << 8
            rb.test(suite, f'{fname} {name}', f'{fname} src', state, resolve,
                    passes=[([('RB_BLENDCONTROL0', [NO_BLEND])],
                             rb.fetch(f'{fname} dst'))],
                    after_passes=[('RB_BLENDCONTROL0', [c | c << 16])])
