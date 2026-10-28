"""The 16_16 and 16_16_FLOAT blenders' alpha and colour factors. The
`targets` random states suggest these, like 32_FLOAT, blend green as the
alpha lane under the alpha control; here each factor runs alone.

Textures (64x32 float4, texel i = x + 64y), channels independent: for
16_16, uniform in [-1.5, 1.5) (as fx16, products stay in range); for
16_16_FLOAT, uniform in [-2^-12, 2^-12) (half bit patterns below 0x0C00
when positive). Texel 0 is 0.

Tests per format: each factor of FACTORS as the colour source factor
(destination ZERO) and, SRC_ALPHA_SATURATE aside, as the colour destination
factor (source ZERO), alpha ONE ADD ZERO; then the same in the alpha control
with colour ONE ADD ZERO. Then each constant factor of CONSTANTS the same
ways, once per constant set of KS. All ADD. Read back raw (copy command 0).
"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpugen  # noqa: E402
import rb  # noqa: E402

ZERO, ONE, ADD = 0, 1, 0
NO_BLEND = 0x00010001
FACTORS = [('SRC_COLOR', 4), ('INV_SRC_COLOR', 5), ('SRC_ALPHA', 6),
           ('INV_SRC_ALPHA', 7), ('DST_COLOR', 8), ('INV_DST_COLOR', 9),
           ('DST_ALPHA', 10), ('INV_DST_ALPHA', 11),
           ('SRC_ALPHA_SATURATE', 16)]
CONSTANTS = [('CONSTANT_COLOR', 12), ('INV_CONSTANT_COLOR', 13),
             ('CONSTANT_ALPHA', 14), ('INV_CONSTANT_ALPHA', 15)]
KS = [(0.3, 0.6, 0.9, 0.1), (-0.2, 0.45, -0.7, 1.3)]
# (name, RB_COLOR_INFO format, texture value range)
FORMATS = [('16_16', 4, 1.5), ('16_16_FLOAT', 6, 2.0 ** -12)]
f2w = gpugen.f2w


def texture(rng, scale):
    return [0, 0, 0, 0] + [f2w(rng.uniform(-scale, scale))
                           for _ in range(4 * (rb.WIDTH * rb.HEIGHT - 1))]


def build(suite):
    rng = random.Random(0x1616)
    suite.set_inputs(rb.RECT, 2)
    for fname, _, scale in FORMATS:
        suite.add_texture(f'{fname} src', texture(rng, scale))
        suite.add_texture(f'{fname} dst', texture(rng, scale))
    resolve = gpugen.resolve_registers(rb.WIDTH, rb.HEIGHT, 6, 4, command=0)
    for fname, rt_format, _ in FORMATS:
        tests = []
        for k, ks in enumerate([KS[0]] + KS):
            factors = FACTORS if k == 0 else CONSTANTS
            tag = '' if k == 0 else f' k{k}'
            for shift, half in ((0, 'colour'), (16, 'alpha')):
                other = (ONE << 16) if shift == 0 else ONE
                tests += [(f'{fname} {half} source {n}{tag}', ks,
                           (code | ADD << 5 | ZERO << 8) << shift | other)
                          for n, code in factors]
                tests += [(f'{fname} {half} dest {n}{tag}', ks,
                           (ZERO | ADD << 5 | code << 8) << shift | other)
                          for n, code in factors if code != 16]
        for name, ks, control in tests:
            state = rb.registers(rt_format) + [
                ('RB_BLEND_RED', [f2w(v) for v in ks])]
            rb.test(suite, name, f'{fname} src', state, resolve,
                    passes=[([('RB_BLENDCONTROL0', [NO_BLEND])],
                             rb.fetch(f'{fname} dst'))],
                    after_passes=[('RB_BLENDCONTROL0', [control])])
